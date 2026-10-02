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
