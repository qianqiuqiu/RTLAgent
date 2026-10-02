"""独立参考模型（devlog #17）：另起一次 LLM 调用，只看规格、不看设计，写一个行为级 SpecModel。

agent 提交时，用自动生成的随机对拍 testbench 比较 TopModule 和 SpecModel。不一致时只把反例（输入/输出值）
告诉 agent，不给 SpecModel 的代码（避免照抄一个同样可能错的模型），由 agent 对照规格判断谁对。

动机：测试先行之后，"改期望值迎合设计"已经消失，剩下的假通过是设计和 testbench 共享同一遍对规格的误读
（devlog #15）。第二遍阅读在不同的上下文里进行（没有 spec_trace、没有设计），误读至少不再是同一遍。
"""

from __future__ import annotations

import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from ..env import interface
from ..env import sim as sim_mod
from ..llm.client import ChatModel
from ..tasks import Task

MODEL_TOP = "SpecModel"

SPEC_MODEL_PROMPT = """\
You are a verification engineer. Write a reference model, not a design: it will be used to check someone else's
implementation of the specification below, so it must follow the specification literally.

{spec}

First, in a few short lines, state for every output whether it is combinational or registered (and on which clock
edge), and what reset does, quoting the specification. Then give one ```verilog code block containing a behavioral
SystemVerilog model named `SpecModel` with exactly the same ports (names, directions, widths) as the module in the
specification. Prefer the plainest code that mirrors the wording of the specification over efficient logic.
Helper modules, if any, must be named with the prefix SpecModel_."""

_CODE_RE = re.compile(r"```(?:verilog|systemverilog|sv|v)?\s*\n(.*?)```", re.S | re.I)
_RESET_RE = re.compile(r"^a?(?:reset|rst)(_?n)?$", re.I)
CYCLES = 300
MAX_REPAIRS = 1

REPAIR_PROMPT = """The model does not compile with Icarus Verilog (-g2012):
{errors}
Reply with the corrected complete ```verilog code block for SpecModel."""

_PLAIN_OUTPUT_RE = re.compile(r"\boutput(\s+)(?!(?:reg|logic|wire|bit|integer|var)\b)")


def normalize_outputs(code: str) -> str:
    """`output [3:0] y` 在 always 里赋值是非法的（qwen 最常见的语法错误，HANDOFF §3）。这是我们自己的参考模型，
    不是被评测的设计，直接改成 `output logic`：对 assign 和 always 都合法。"""
    return _PLAIN_OUTPUT_RE.sub(r"output logic\1", code)
MAX_SHOWN = 5


def extract_model(text: str, task_top: str) -> str | None:
    blocks = _CODE_RE.findall(text or "")
    code = next((b for b in blocks if re.search(rf"\bmodule\s+({MODEL_TOP}|{task_top})\b", b)), None)
    if code is None:
        return None
    # 模型偶尔照抄规格里的模块名
    return re.sub(rf"\bmodule\s+{task_top}\b", f"module {MODEL_TOP}", code)


@dataclass
class CheckResult:
    status: str                 # agree | disagree | skipped
    report: str = ""
    checks: int = 0
    diffs: int = 0

    def to_dict(self) -> dict:
        return {"status": self.status, "checks": self.checks, "diffs": self.diffs, "report": self.report[:2000]}


def _rand_expr(width: int) -> str:
    n = (width + 31) // 32
    parts = ", ".join(["$urandom"] * n)
    return f"{{{parts}}}" if n > 1 else "$urandom"


def make_diff_tb(ports: dict[str, tuple[str, int]], dut_top: str, cycles: int = CYCLES) -> str:
    """通用随机对拍：时序电路在下降沿比较、比较后换输入；组合电路每 10 个时间单位换一次输入。
    复位口（reset/areset/rst[_n]）开头保持两个周期，之后以 1/16 的概率随机拉起。
    比较方式和 VerilogEval 一样：参考模型输出为 X 的位不比较。"""
    ins = [(n, w) for n, (d, w) in ports.items() if d == "input"]
    outs = [(n, w) for n, (d, w) in ports.items() if d == "output"]
    clk = next((n for n, w in ins if w == 1 and n.lower() in ("clk", "clock")), None)
    resets = {n: (n.lower().endswith("n")) for n, w in ins if w == 1 and _RESET_RE.match(n)}
    data = [(n, w) for n, w in ins if n != clk and n not in resets]

    def decl(w: int) -> str:
        return f"[{w - 1}:0] " if w > 1 else ""

    lines = ["`timescale 1ps/1ps", "module crosscheck_tb;"]
    lines += [f"  reg {decl(w)}{n};" for n, w in ins]
    lines += [f"  wire {decl(w)}ref_{n}, dut_{n};" for n, w in outs]
    conns = lambda pre: ", ".join([f".{n}({n})" for n, _ in ins] + [f".{n}({pre}{n})" for n, _ in outs])
    lines += [f"  {MODEL_TOP} ref_model({conns('ref_')});", f"  {dut_top} dut({conns('dut_')});"]
    lines += ["  integer checks = 0, diffs = 0, i;"]
    ref_vec = "{" + ", ".join(f"ref_{n}" for n, _ in outs) + "}"
    dut_vec = "{" + ", ".join(f"dut_{n}" for n, _ in outs) + "}"
    fmt_in = " ".join(f"{n}=%h" for n, _ in ins if n != clk)
    args_in = ", ".join(n for n, _ in ins if n != clk)
    fmt_out = lambda pre: " ".join(f"{n}=%h" for n, _ in outs)
    args_out = lambda pre: ", ".join(f"{pre}{n}" for n, _ in outs)
    show = ", ".join(a for a in (args_in, args_out("ref_"), args_out("dut_")) if a)
    lines += [
        "  task check; begin",
        "    checks = checks + 1;",
        f"    if ({ref_vec} !== ({ref_vec} ^ {dut_vec} ^ {ref_vec})) begin",
        "      diffs = diffs + 1;",
        f"      if (diffs <= {MAX_SHOWN}) $display(\"DIFF t=%0t | inputs: {fmt_in} | spec model: {fmt_out('ref_')} | "
        f"yours: {fmt_out('dut_')}\", $time, {show});",
        "    end",
        "  end endtask",
        "  task drive(input integer in_reset); begin",
    ]
    lines += [f"    {n} = {_rand_expr(w)};" for n, w in data]
    for n, active_low in resets.items():
        on, off = ("1'b0", "1'b1") if active_low else ("1'b1", "1'b0")
        lines.append(f"    {n} = (in_reset || ($urandom % 16 == 0)) ? {on} : {off};")
    lines.append("  end endtask")
    if clk:
        lines += [f"  initial {clk} = 0;", f"  always #5 {clk} = ~{clk};"]
        body = [
            "    drive(1);",
            f"    for (i = 0; i < {cycles}; i = i + 1) begin",
            f"      @(negedge {clk}); check(); drive(i < 2);",
            "    end",
        ]
    else:
        body = [f"    for (i = 0; i < {cycles}; i = i + 1) begin drive(0); #5; check(); #5; end"]
    lines += ["  initial begin", *body,
              '    $display("CROSSCHECK checks=%0d diffs=%0d", checks, diffs);', "    $finish;", "  end", "endmodule", ""]
    return "\n".join(lines)


_SUMMARY_RE = re.compile(r"CROSSCHECK checks=(\d+) diffs=(\d+)")


@dataclass
class SpecOracle:
    """持有独立参考模型；check(design) 返回对拍结果。"""

    task: Task
    code: str | None
    status: str                        # ok | no_code | bad_model
    detail: str = ""
    ports: dict | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    log: list[dict] = field(default_factory=list)

    @classmethod
    def build(cls, llm: ChatModel, task: Task) -> "SpecOracle":
        messages = [{"role": "user", "content": SPEC_MODEL_PROMPT.format(spec=task.spec.strip())}]
        o = cls(task, None, "no_code")
        for attempt in range(1 + MAX_REPAIRS):
            resp = llm.chat(messages)
            o.prompt_tokens += resp.prompt_tokens
            o.completion_tokens += resp.completion_tokens
            o.code = extract_model(resp.content or "", task.top)
            if o.code is None:
                o.status, o.detail = "no_code", "no SpecModel code block in the reply"
                return o
            o.code = normalize_outputs(o.code)
            errors = o._validate()
            if not errors:
                o.status, o.detail = "ok", f"repaired x{attempt}" if attempt else ""
                return o
            o.status, o.detail = "bad_model", errors
            messages += [{"role": "assistant", "content": resp.content or ""},
                         {"role": "user", "content": REPAIR_PROMPT.format(errors=errors)}]
        return o

    def _validate(self) -> str:
        """编译 SpecModel 并抽取端口；返回错误信息，空串表示可用。"""
        with tempfile.TemporaryDirectory(prefix="specmodel_") as d:
            src = Path(d) / "spec_model.sv"
            src.write_text(self.code)
            r = sim_mod.compile_and_run([src], MODEL_TOP, Path(d), timeout=10, vcd=False)
            if not r.compile_ok:
                return "compile errors: " + "; ".join(str(x) for x in r.compile_diags if x.severity == "error")[:600]
            self.ports = interface.extract_ports(src, MODEL_TOP)
            return "" if self.ports is not None else "cannot extract SpecModel ports with yosys"

    def check(self, design: str) -> CheckResult:
        if self.status != "ok":
            return CheckResult("skipped", self.detail or self.status)
        d = Path(tempfile.mkdtemp(prefix="crosscheck_"))
        try:
            dut = d / "dut.sv"
            dut.write_text(design)
            dut_ports = interface.extract_ports(dut, self.task.top)
            if dut_ports is not None and dut_ports != self.ports:
                problems = interface.diff_ports(self.ports, dut_ports)
                return CheckResult("disagree", "ports differ from the independent model: " + "; ".join(problems))
            (d / "spec_model.sv").write_text(self.code)
            (d / "tb.sv").write_text(make_diff_tb(self.ports, self.task.top))
            r = sim_mod.compile_and_run([dut, d / "spec_model.sv", d / "tb.sv"], "crosscheck_tb", d, timeout=20, vcd=False)
            m = _SUMMARY_RE.search(r.stdout or "")
            if not r.compile_ok or r.timed_out or not m:
                return CheckResult("skipped", "cross-check simulation failed (compile error, timeout or no summary)")
            checks, diffs = int(m[1]), int(m[2])
            if diffs == 0:
                return CheckResult("agree", checks=checks)
            shown = [ln for ln in r.stdout.splitlines() if ln.startswith("DIFF")]
            return CheckResult("disagree", "\n".join(shown), checks, diffs)
        finally:
            shutil.rmtree(d, ignore_errors=True)


DISAGREE_MESSAGE = """\
Submission paused for one cross-check. A separate reader wrote an independent model from the specification alone
(it never saw your files) and compared it with TopModule.sv on random stimulus (inputs change after each falling
edge; outputs compared at the falling edge, before the inputs change; reset asserted for the first two cycles and
randomly afterwards). They disagree on {diffs} of {checks} checks:
{report}
The independent model may be wrong too. For each counterexample, work out from the specification text which output
is correct (quote the sentence). If your design is right, call submit again unchanged; otherwise fix the design,
re-run your testbench, and submit."""
