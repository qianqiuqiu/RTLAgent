import json


from rtlagent.env import RTLEnv
from rtlagent.tools import ToolContext, default_registry

from .conftest import needs_data, needs_eda

pytestmark = [needs_data]

# 注意：参考实现带 initial q = 0，规格里没写，这是 VerilogEval 的隐含假设
GOOD = "module TopModule(input clk, input [7:0] d, output reg [7:0] q);\n  initial q = 8'h0;\n  always @(posedge clk) q <= d;\nendmodule\n"
TB = """module tb;
  reg clk = 0; reg [7:0] d; wire [7:0] q; integer errs = 0;
  TopModule dut(.clk(clk), .d(d), .q(q));
  always #5 clk = ~clk;
  initial begin $dumpfile("wave.vcd"); $dumpvars(0, tb); end
  initial begin
    d = 8'h00;
    repeat (4) begin @(negedge clk); d = d + 8'h11; @(negedge clk);
      if (q !== d) begin errs = errs + 1; $display("MISMATCH at time %0t: q expected %h got %h", $time, d, q); end
    end
    $display("Mismatches: %0d", errs); $finish;
  end
endmodule
"""


def _ctx(tmp_path, task):
    return ToolContext(workspace=tmp_path, task=task, env=RTLEnv(task, with_synth=False))


def test_registry_errors_are_returned_not_raised(tmp_path, task):
    reg, ctx = default_registry(), _ctx(tmp_path, task)
    assert reg.call(ctx, "nope", "{}").is_error
    assert reg.call(ctx, "read_file", "{bad json").is_error
    assert reg.call(ctx, "read_file", '{"path": "x.sv", "bogus": 1}').is_error
    r = reg.call(ctx, "write_file", '{"path": "../escape.sv", "content": "x"}')
    assert r.is_error and "escapes" in r.content


def test_edit_file_requires_unique_match(tmp_path, task):
    reg, ctx = default_registry(), _ctx(tmp_path, task)
    reg.call(ctx, "write_file", '{"path": "a.sv", "content": "x x"}')
    assert reg.call(ctx, "edit_file", '{"path": "a.sv", "old": "x", "new": "y"}').is_error
    assert not reg.call(ctx, "edit_file", '{"path": "a.sv", "old": "x x", "new": "y"}').is_error
    assert (tmp_path / "a.sv").read_text() == "y"


@needs_eda
def test_lint_simulate_wave_synth(tmp_path, task):
    import json

    reg, ctx = default_registry(), _ctx(tmp_path, task)
    (tmp_path / "TopModule.sv").write_text(GOOD)
    (tmp_path / "tb.sv").write_text(TB)
    assert "syntax OK" in reg.call(ctx, "lint", "{}").content

    out = reg.call(ctx, "simulate", json.dumps({"files": ["TopModule.sv", "tb.sv"]}))
    assert "Mismatches: 0" in out.content and "wave.vcd" in out.content

    wave = reg.call(ctx, "inspect_wave", json.dumps({"signals": ["d", "q"], "start": 0, "end": 40}))
    assert "tb.d" in wave.content and "8'h11" in wave.content

    (tmp_path / "TopModule.sv").write_text(GOOD.replace("q <= d", "q <= ~d"))
    bad = reg.call(ctx, "simulate", json.dumps({"files": ["TopModule.sv", "tb.sv"]}))
    assert "MISMATCH" in bad.content

    syn = reg.call(ctx, "synthesize", "{}")
    assert "synthesis OK" in syn.content and syn.data["cells"] > 0


@needs_eda
def test_synthesize_flags_latches(tmp_path, task):
    reg, ctx = default_registry(), _ctx(tmp_path, task)
    (tmp_path / "TopModule.sv").write_text(
        "module TopModule(input clk, input [7:0] d, output reg [7:0] q);\n"
        "  always @(*) if (clk) q = d;\nendmodule\n"
    )
    assert "latches" in reg.call(ctx, "synthesize", "{}").content


def test_dut_internal_refs_flags_only_internal_signals():
    from rtlagent.tools.eda import dut_internal_refs

    design = "module TopModule(input clk, input [7:0] in, output reg [7:0] anyedge);\n  reg [7:0] in_d;\nendmodule\n"
    tb = (
        "module tb; TopModule dut(.clk(clk), .in(in), .anyedge(anyedge));\n"
        "  always @(negedge clk) if (anyedge !== (in ^ dut.in_d)) errs++; // tb.dut.state\n"
        "  initial $display(\"%h\", dut.anyedge);\nendmodule\n"
    )
    assert dut_internal_refs(design, [tb], "TopModule") == ["dut.in_d"]
    # 参数化实例、非 ANSI 端口声明
    design2 = "module TopModule(a, y);\n  input a;\n  output y;\n  wire t;\nendmodule\n"
    tb2 = "module tb; TopModule #(.W(1)) u0 (.a(a), .y(y)); initial if (u0.y !== u0.t) $display(1); endmodule"
    assert dut_internal_refs(design2, [tb2], "TopModule") == ["u0.t"]
    assert dut_internal_refs(design2, ["module tb; TopModule u(.a(a), .y(y)); endmodule"], "TopModule") == []


@needs_eda
def test_simulate_does_not_snapshot_self_confirming_testbench(tmp_path, task):
    """testbench 用 DUT 内部状态当期望值时，Mismatches: 0 不算自测通过（Prob045 v2 的失败模式）。"""
    reg, ctx = default_registry(), _ctx(tmp_path, task)
    design = GOOD.replace("always @(posedge clk) q <= d;", "reg [7:0] last; always @(posedge clk) begin q <= ~d; last <= ~d; end")
    peek = TB.replace("if (q !== d)", "if (q !== dut.last)")
    reg.call(ctx, "write_file", json.dumps({"path": "TopModule.sv", "content": design}))
    reg.call(ctx, "write_file", json.dumps({"path": "tb.sv", "content": peek}))
    out = reg.call(ctx, "simulate", '{"files": ["TopModule.sv", "tb.sv"]}')
    assert "Mismatches: 0" in out.content and "NOT COUNTED AS VERIFIED" in out.content and "dut.last" in out.content
    assert ctx.verified_code is None
    # 关闭检查（消融）时保持旧行为
    ctx.extra["check_tb_independence"] = False
    out = reg.call(ctx, "simulate", '{"files": ["TopModule.sv", "tb.sv"]}')
    assert "ALL CHECKS PASSED" in out.content and ctx.verified_code == design


def test_edit_file_tolerates_whitespace_differences(tmp_path, task):
    reg, ctx = default_registry(), _ctx(tmp_path, task)
    reg.call(ctx, "write_file", json.dumps({"path": "tb.sv", "content": "    reset = 1;\n    #2 reset = 0;\n"}))
    r = reg.call(ctx, "edit_file", json.dumps({"path": "tb.sv", "old": "  reset = 1;  #2 reset = 0;", "new": "reset = 1; repeat (2) @(posedge clk); reset = 0;"}))
    assert not r.is_error and "ignoring whitespace" in r.content
    assert (tmp_path / "tb.sv").read_text() == "    reset = 1; repeat (2) @(posedge clk); reset = 0;\n"
    # 忽略空白后仍然多处匹配 / 找不到：报错
    reg.call(ctx, "write_file", json.dumps({"path": "a.sv", "content": "a  b\na b\n"}))
    assert reg.call(ctx, "edit_file", json.dumps({"path": "a.sv", "old": "a\tb", "new": "c"})).is_error
    assert reg.call(ctx, "edit_file", json.dumps({"path": "a.sv", "old": "zzz", "new": "c"})).is_error


@needs_eda
def test_simulate_warns_on_silent_runs(tmp_path, task):
    """testbench 没有时钟发生器：事件队列耗尽、没有 $finish，必须明确告诉模型（v3b 的失败模式）。"""
    reg, ctx = default_registry(), _ctx(tmp_path, task)
    reg.call(ctx, "write_file", json.dumps({"path": "TopModule.sv", "content": GOOD}))
    reg.call(ctx, "write_file", json.dumps({"path": "tb.sv", "content": TB.replace("always #5 clk = ~clk;", "")}))
    out = reg.call(ctx, "simulate", '{"files": ["TopModule.sv", "tb.sv"]}')
    assert "without reaching $finish" in out.content and "clock generator" in out.content
    assert ctx.verified_code is None
    no_summary = TB.replace('$display("Mismatches: %0d", errs);', "")
    reg.call(ctx, "write_file", json.dumps({"path": "tb.sv", "content": no_summary}))
    out = reg.call(ctx, "simulate", '{"files": ["TopModule.sv", "tb.sv"]}')
    assert "never printed a `Mismatches: <n>`" in out.content
    reg.call(ctx, "write_file", json.dumps({"path": "tb.sv", "content": TB}))
    out = reg.call(ctx, "simulate", '{"files": ["TopModule.sv", "tb.sv"]}')
    assert "WARNING" not in out.content and "ALL CHECKS PASSED" in out.content


@needs_eda
def test_diff_tb_combinational_and_reset(tmp_path):
    """通用对拍 testbench：组合电路、低有效复位口、宽总线都能编译运行。"""
    from rtlagent.agent.crosscheck import MODEL_TOP, make_diff_tb
    from rtlagent.env import sim

    ports = {"a": ("input", 40), "b": ("input", 1), "y": ("output", 40)}
    (tmp_path / "m.sv").write_text(f"module {MODEL_TOP}(input [39:0] a, input b, output [39:0] y); assign y = b ? a : ~a; endmodule")
    (tmp_path / "d.sv").write_text("module TopModule(input [39:0] a, input b, output [39:0] y); assign y = a; endmodule")
    (tmp_path / "tb.sv").write_text(make_diff_tb(ports, "TopModule", cycles=50))
    r = sim.compile_and_run([tmp_path / "m.sv", tmp_path / "d.sv", tmp_path / "tb.sv"], "crosscheck_tb", tmp_path, vcd=False)
    assert r.compile_ok and "CROSSCHECK checks=50" in r.stdout and "DIFF t=" in r.stdout

    ports = {"clk": ("input", 1), "resetn": ("input", 1), "q": ("output", 4)}
    body = "always @(posedge clk) if (!resetn) q <= 0; else q <= q + 1;"
    (tmp_path / "m.sv").write_text(f"module {MODEL_TOP}(input clk, input resetn, output reg [3:0] q); {body} endmodule")
    (tmp_path / "d.sv").write_text(f"module TopModule(input clk, input resetn, output reg [3:0] q); {body} endmodule")
    (tmp_path / "tb.sv").write_text(make_diff_tb(ports, "TopModule", cycles=50))
    r = sim.compile_and_run([tmp_path / "m.sv", tmp_path / "d.sv", tmp_path / "tb.sv"], "crosscheck_tb", tmp_path, vcd=False)
    assert "CROSSCHECK checks=50 diffs=0" in r.stdout
