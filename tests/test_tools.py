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
