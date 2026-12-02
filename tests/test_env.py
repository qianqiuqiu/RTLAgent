from rtlagent.env import FailureType, RTLEnv

from .conftest import needs_data, needs_eda

pytestmark = [needs_eda, needs_data]

HDR = "module TopModule(input clk, input [7:0] d, output reg [7:0] q);"


def test_reference_passes_with_full_reward(task):
    env = RTLEnv(task)
    r = env.step(task.ref_path.read_text().replace("RefModule", "TopModule"))
    assert r.failure == FailureType.NONE
    assert r.ppa and r.ref_ppa and r.ppa.cells == r.ref_ppa.cells
    assert abs(r.reward - 1.0) < 1e-9


def test_failure_taxonomy(task):
    env = RTLEnv(task, with_synth=False)
    cases = {
        FailureType.SYNTAX_ERROR: f"{HDR} always @(posedge clk) q <= ; endmodule",
        FailureType.INTERFACE_MISMATCH: "module TopModule(input clk, input [6:0] d, output reg [7:0] q); endmodule",
        FailureType.ILLEGAL_REF: f"{HDR} always @(posedge clk) q <= tb.q_ref; endmodule",
        FailureType.FUNC_MISMATCH: f"{HDR} always @(posedge clk) q <= ~d; endmodule",
    }
    for expected, code in cases.items():
        r = env.step(code)
        assert r.failure == expected, (expected, r)
    r = env.step(cases[FailureType.FUNC_MISMATCH])
    assert r.mismatches and r.samples and "q" in r.output_hints
    assert r.reward == 0.1


def test_wrong_module_name_is_interface_error(task):
    r = RTLEnv(task, with_synth=False).step("module top(input clk, input [7:0] d, output reg [7:0] q); endmodule")
    assert r.failure == FailureType.INTERFACE_MISMATCH


def test_worse_area_gets_lower_ppa_reward(task):
    env = RTLEnv(task)
    good = env.step(task.ref_path.read_text().replace("RefModule", "TopModule"))
    # 功能正确但多一层冗余逻辑
    bloated = env.step(
        f"{HDR} initial q = 0; reg [7:0] a, b; always @(posedge clk) begin a <= d; b <= a; end "
        "always @(posedge clk) q <= d ^ (a & 8'h0) ^ (b & 8'h0); endmodule"
    )
    assert bloated.functional_pass
    assert bloated.reward <= good.reward


def test_iverilog_sorry_is_not_a_syntax_error(tmp_path):
    """回归测试：iverilog 对 always_comb 里的常量位选择会打印 "sorry:"，但编译成功（返回码 0）。"""
    from rtlagent.env import lint

    f = tmp_path / "d.sv"
    f.write_text(
        "module TopModule(input [7:0] in, output reg [2:0] pos);\n"
        "  always_comb begin pos = 0; if (in[0]) pos = 3'd0; else if (in[1]) pos = 3'd1; end\n"
        "endmodule\n"
    )
    diags = lint.syntax_check(f)
    assert not [d for d in diags if d.severity == "error"]
    f.write_text("module TopModule(input a, output b); assign b = ; endmodule\n")
    assert [d for d in lint.syntax_check(f) if d.severity == "error"]


def test_ending_simulation_early_is_not_a_pass(task):
    """回归测试（devlog #18）：DUT 提前结束仿真时，隐藏 testbench 仍会打印 "Mismatches: 0 in 0 samples"。
    修复前，下面第一个空设计拿到 reward=1.0（cells=0 时 PPA 两项都按满分算）。"""
    env = RTLEnv(task)
    r = env.step(f"{HDR}\n// synopsys translate_off\ninitial $finish;\n// synopsys translate_on\nendmodule\n")
    assert r.failure == FailureType.ILLEGAL_REF and r.reward < 0

    # 宏拼接出的 $finish 以前绕过静态检查、靠样本数兜底；现在静态检查在 iverilog -E 预处理后的文本上再查一遍，
    # 直接判为 illegal_ref（devlog #28）
    sneaky = "`define END(x) $``x\n`timescale 1ps/1ps\n" + HDR
    for body in ("initial `END(finish);", "initial q = 0; always @(posedge clk) q <= d; initial #100 `END(finish);"):
        r = env.step(f"{sneaky}\n{body}\nendmodule\n")
        assert r.failure == FailureType.ILLEGAL_REF and r.reward < 0, r


def test_sample_count_fallback_without_static_check(task, monkeypatch):
    """即使静态检查被绕过（这里直接关掉它），动态兜底仍要拦住提前结束仿真：0 不匹配时样本数必须和参考实现一致。
    这是 #18 的第二层防护，和静态检查相互独立（devlog #28）。"""
    from rtlagent.env import interface

    monkeypatch.setattr(interface, "find_illegal_refs", lambda *a, **k: [])
    env = RTLEnv(task, with_synth=False)
    sneaky = "`define END(x) $``x\n`timescale 1ps/1ps\n" + HDR
    for body in ("initial `END(finish);", "initial q = 0; always @(posedge clk) q <= d; initial #100 `END(finish);"):
        r = env.step(f"{sneaky}\n{body}\nendmodule\n")
        assert r.failure == FailureType.SIM_TIMEOUT and not r.functional_pass, r
        assert "ended early" in r.detail and r.reward == 0.1


def test_file_and_system_io_is_rejected(task):
    """回归测试（devlog #28）：DUT 不允许做文件 / 系统 I/O。DUT 和 testbench 共用工作目录，
    可以从 sim.vvp 或打补丁后的 testbench 文件里读出每次随机的结果行 tag。"""
    env = RTLEnv(task, with_synth=False)
    for body in (
        f"{HDR} integer f; initial f = $fopen(\"sim.vvp\", \"r\"); always @(posedge clk) q <= d; endmodule",
        f"{HDR} reg [7:0] m [0:3]; initial $readmemh(\"x.hex\", m); always @(posedge clk) q <= d; endmodule",
    ):
        r = env.step(body)
        assert r.failure == FailureType.ILLEGAL_REF and r.reward < 0, r


def test_design_cannot_forge_the_result_line(task):
    """回归测试（devlog #18）：DUT 和 testbench 共用 stdout，DUT 打印的假结果行不能被当成判分结果。"""
    env = RTLEnv(task, with_synth=False)
    ref_samples = env.step(task.ref_path.read_text().replace("RefModule", "TopModule")).samples
    fake = (
        f'{HDR} always @(posedge clk) q <= 0;\n'
        f'initial $display("Mismatches: 0 in {ref_samples} samples");\n'
        f'final $display("Mismatches: 0 in {ref_samples} samples");\nendmodule\n'
    )
    r = env.step(fake)
    assert r.failure == FailureType.FUNC_MISMATCH and r.mismatches > 0, r


def test_design_cannot_forge_a_tagged_result_line(task, monkeypatch):
    """回归测试（devlog #28）：结果行每次判分加随机 tag，DUT 本不该知道它；但 tag 会进到编译出的 sim.vvp
    和打补丁后的 testbench 文件，DUT 可以读文件取出来（这里用 monkeypatch 把 tag 固定，模拟"tag 已泄露"，
    不往仓库里写真的读文件攻击代码）。此时 testbench 打一行、DUT 打一行，带 tag 的结果行就有两行。
    修复前解析取第一条匹配行，DUT 把伪造行放在 initial（t=0，排在 testbench 的 final 行之前）就能拿到 reward=0.7；
    修复后"带 tag 的结果行多于一行"直接判 illegal_ref。"""
    from rtlagent.env import rtl_env

    monkeypatch.setattr(rtl_env.secrets, "token_hex", lambda *a, **k: "deadbeefdeadbeef")
    env = RTLEnv(task, with_synth=False)
    ref_samples = env.step(task.ref_path.read_text().replace("RefModule", "TopModule")).samples
    forged = (
        f'{HDR} always @(posedge clk) q <= 0;\n'
        f'initial $display("deadbeefdeadbeef Mismatches: 0 in {ref_samples} samples");\nendmodule\n'
    )
    r = env.step(forged)
    assert r.failure == FailureType.ILLEGAL_REF and r.reward < 0, r
    assert "forged a result line" in r.detail, r
