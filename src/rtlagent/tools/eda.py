"""EDA 工具：lint / simulate / inspect_wave / synthesize / submit。

原则：返回给模型的是"结构化、已压缩"的结果，而不是原始工具输出。
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from ..context import compress_log
from ..env import lint as lint_mod
from ..env import sim as sim_mod
from ..env import synth as synth_mod
from ..env import vcd as vcd_mod
from ..env.interface import find_illegal_refs
from .base import Tool, ToolContext, ToolError, ToolResult

MAX_DIAGS = 15
MAX_CROSS_CHECK_PAUSES = 2  # 每道题最多因对拍不一致暂停两次提交，避免来回拉扯
_PASS_RE = re.compile(r"^\s*Mismatches:\s*0\b", re.M)
# 失败行：单数 MISMATCH（不含 "Mismatches: 0" 汇总行）、FAIL、非零的 error；"Errors: 0" 不算
_FAIL_RE = re.compile(r"\bmismatch\b|\bfail(?:ed|ure)?\b|\berrors?\b(?!\s*[:=]\s*0\b)", re.I)


_COMMENT_RE = re.compile(r"//.*|/\*[\s\S]*?\*/")
_IDENT_RE = re.compile(r"[A-Za-z_]\w*")


def _design_ports(design: str, top: str) -> set[str]:
    """粗略取 DUT 的端口名：模块头里的标识符 + input/output/inout 声明行里的标识符（宁可多放行）。"""
    design = _COMMENT_RE.sub("", design)
    names: set[str] = set()
    m = re.search(rf"\bmodule\s+{top}\b([\s\S]*?\)\s*;)", design)
    if m:
        names |= set(_IDENT_RE.findall(m.group(1)))
    for ln in design.splitlines():
        if re.match(r"\s*(input|output|inout)\b", ln):
            names |= set(_IDENT_RE.findall(ln))
    return names


def dut_internal_refs(design: str, testbenches: list[str], top: str) -> list[str]:
    """testbench 里对 DUT 内部信号的层次化引用（如 dut.prev_in）。
    用 DUT 自己的内部状态算期望值，等于让设计给自己判分：设计错了，期望值跟着错（devlog #13）。"""
    ports = _design_ports(design, top)
    refs: set[str] = set()
    for tb in testbenches:
        tb = _COMMENT_RE.sub("", tb)
        for inst in re.findall(rf"\b{top}\s*(?:#\s*\([^;]*?\)\s*)?(\w+)\s*\(", tb):
            for sig in re.findall(rf"\b{inst}\s*\.\s*(\w+)", tb):
                if sig not in ports:
                    refs.add(f"{inst}.{sig}")
    return sorted(refs)


def _fmt_diags(diags, limit: int = MAX_DIAGS) -> str:
    lines = [f"- {d}" for d in diags[:limit]]
    if len(diags) > limit:
        lines.append(f"- ... {len(diags) - limit} more")
    return "\n".join(lines)


def lint(ctx: ToolContext, path: str = "TopModule.sv") -> ToolResult:
    src = ctx.resolve(path)
    if not src.is_file():
        raise ToolError(f"file not found: {path}")
    errors = [d for d in lint_mod.syntax_check(src) if d.severity == "error"]
    if errors:
        return ToolResult(f"SYNTAX ERRORS ({len(errors)}):\n{_fmt_diags(errors)}", data={"errors": len(errors)})
    top = ctx.task.top if f"module {ctx.task.top}" in src.read_text() else None
    vl = lint_mod.verilator_lint(src, top)
    vl_err = [d for d in vl if d.severity == "error"]
    vl_warn = [d for d in vl if d.severity == "warning"]
    out = ["syntax OK (iverilog)."]
    if vl_err:
        out.append(f"verilator errors ({len(vl_err)}):\n{_fmt_diags(vl_err)}")
    if vl_warn:
        out.append(f"verilator warnings ({len(vl_warn)}):\n{_fmt_diags(vl_warn)}")
    if not vl:
        out.append("verilator: clean.")
    return ToolResult("\n".join(out), data={"errors": len(vl_err), "warnings": len(vl_warn)})


def simulate(ctx: ToolContext, files: list[str], top: str = "tb", timeout: int = 20) -> ToolResult:
    srcs = []
    for f in files:
        p = ctx.resolve(f)
        if not p.is_file():
            raise ToolError(f"file not found: {f}")
        srcs.append(p)
    sim_dir = ctx.workspace / ".sim"
    shutil.rmtree(sim_dir, ignore_errors=True)
    sim_dir.mkdir()
    r = sim_mod.compile_and_run(srcs, top, sim_dir, timeout=min(timeout, 60))
    if not r.compile_ok:
        errs = [d for d in r.compile_diags if d.severity == "error"]
        return ToolResult(f"COMPILE FAILED ({len(errs)} errors):\n{_fmt_diags(errs)}", data={"compile_ok": False})
    parts = []
    if r.timed_out:
        parts.append(
            f"SIMULATION TIMED OUT after {timeout}s (missing $finish? combinational loop? clock never stops?)."
        )
    parts.append("simulation output:\n" + (compress_log(r.stdout.strip()) or "(no output)"))
    # 静默失败：没有 $finish 说明事件队列空了（常见：testbench 没有时钟发生器），没有汇总行说明什么都没检查。
    # v3b 里有两条轨迹各花了约 18 轮盯着只有一行 "VCD info" 的输出（devlog #13）
    if not r.timed_out and "$finish called" not in r.stdout:
        parts.append(
            "WARNING: the simulation stopped without reaching $finish because no events were left to run. Usually "
            "the testbench has no clock generator (e.g. `always #5 clk = ~clk;`) or waits for an event that never "
            "happens. The output above is everything it printed."
        )
    elif not r.timed_out and not re.search(r"^\s*Mismatches:\s*\d+", r.stdout, re.M):
        parts.append("WARNING: the testbench never printed a `Mismatches: <n>` summary line, so this run verified nothing.")
    # 自测通过：按约定输出了 "Mismatches: 0" 且没有失败行。给设计做快照，并提示可以提交
    passed = (
        not r.timed_out
        and bool(_PASS_RE.search(r.stdout))
        and not any(_FAIL_RE.search(ln) for ln in r.stdout.splitlines() if not _PASS_RE.match(ln))
    )
    design = ctx.workspace / f"{ctx.task.top}.sv"
    has_design = design.is_file() and any(Path(f).name == design.name for f in files)
    peeks = []
    if passed and has_design and ctx.extra.get("check_tb_independence", True):
        tbs = [p.read_text() for p in srcs if p.name != design.name]
        peeks = dut_internal_refs(design.read_text(), tbs, ctx.task.top)
    if peeks:
        parts.append(
            f"NOT COUNTED AS VERIFIED: the testbench reads DUT-internal signals ({', '.join(peeks[:5])}). Expected "
            "values derived from the design's own state agree with the design even when it is wrong. Compute "
            "expected values only from the testbench inputs and the spec (keep your own reference state in the "
            "testbench), then simulate again."
        )
    elif passed and has_design:
        ctx.verified_code = design.read_text()
        parts.append(
            "ALL CHECKS PASSED (Mismatches: 0). A snapshot of TopModule.sv was saved. If your testbench covers the "
            "spec (resets, corner cases, random stimulus), call submit now; avoid further changes without a concrete bug."
        )
    wave = sim_dir / "wave.vcd"
    if wave.exists() and not passed:
        parts.append("waveform: wave.vcd available -> use inspect_wave to look at signals around a failure time.")
    return ToolResult(
        "\n".join(parts),
        data={"compile_ok": True, "timed_out": r.timed_out, "passed": passed, "dut_internal_refs": peeks},
    )


def inspect_wave(ctx: ToolContext, signals: list[str], start: int, end: int) -> str:
    wave = ctx.workspace / ".sim" / "wave.vcd"
    if not wave.exists():
        raise ToolError(
            'no wave.vcd from the last simulation. Add `initial begin $dumpfile("wave.vcd"); $dumpvars(0, tb); end` '
            "to your testbench and simulate again."
        )
    if end < start:
        raise ToolError("end must be >= start")
    return vcd_mod.query(vcd_mod.parse_vcd(wave), signals, start, end)


def synthesize(ctx: ToolContext, path: str = "TopModule.sv") -> ToolResult:
    src = ctx.resolve(path)
    if not src.is_file():
        raise ToolError(f"file not found: {path}")
    work = ctx.workspace / ".synth"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    dst = work / src.name
    dst.write_text(src.read_text())
    r = synth_mod.synthesize(dst, ctx.task.top)
    if not r.ok:
        return ToolResult(f"SYNTHESIS FAILED:\n{r.error}", data={"ok": False})
    ppa = r.ppa
    top_cells = sorted(ppa.cell_breakdown.items(), key=lambda kv: -kv[1])[:8]
    out = [f"synthesis OK. cells={ppa.cells}, logic depth={ppa.depth}", "cells by type: " + ", ".join(f"{k}={v}" for k, v in top_cells)]
    latches = {k: v for k, v in ppa.cell_breakdown.items() if "DLATCH" in k}
    if latches:
        out.append(f"WARNING: latches inferred {latches} -- usually an incomplete if/case in combinational logic.")
    return ToolResult("\n".join(out), data={"ok": True, "cells": ppa.cells, "depth": ppa.depth})


def submit(ctx: ToolContext, path: str = "TopModule.sv") -> ToolResult:
    src = ctx.resolve(path)
    if not src.is_file():
        raise ToolError(f"file not found: {path}")
    code = src.read_text()
    if find_illegal_refs(code):
        # 提前拦截，给模型一次改正机会；真正判分时环境还会再查一次
        raise ToolError("submission must contain only the design; remove testbench modules / references to tb.*")
    oracle = ctx.extra.get("spec_oracle")
    cleared = ctx.extra.setdefault("cross_check_cleared", set())
    if oracle is not None and code not in cleared and len(cleared) < MAX_CROSS_CHECK_PAUSES:
        # 独立参考模型对拍（devlog #17）：不一致时暂停一次提交，同一份代码再次提交就放行
        cc = oracle.check(code)
        ctx.extra.setdefault("cross_checks", []).append(cc.to_dict())
        if cc.status == "disagree":
            cleared.add(code)
            from ..agent.crosscheck import DISAGREE_MESSAGE

            msg = (DISAGREE_MESSAGE.format(diffs=cc.diffs, checks=cc.checks, report=cc.report) if cc.checks
                   else f"Submission paused for one cross-check: {cc.report}. Check the port list against the "
                        "specification; if yours is right, call submit again unchanged.")
            return ToolResult(msg, data={"cross_check": cc.to_dict()})
    res = ctx.env.step(code)
    ctx.submitted = res
    ctx.extra["submitted_code"] = code
    return ToolResult(
        f"submitted. hidden evaluation: {res.failure.value}, reward={res.reward:.3f}",
        terminal=True,
        data=res.to_dict(),
    )


EDA_TOOLS = [
    Tool(
        "lint",
        "Syntax check (iverilog) + lint (verilator -Wall) a design file. Returns structured errors/warnings.",
        {"type": "object", "properties": {"path": {"type": "string", "default": "TopModule.sv"}}},
        lint,
    ),
    Tool(
        "simulate",
        "Compile and run a simulation with iverilog (SystemVerilog-2012). Pass your design file(s) and your own "
        "self-checking testbench. Output is compressed to error/mismatch lines plus head/tail.",
        {
            "type": "object",
            "properties": {
                "files": {"type": "array", "items": {"type": "string"}, "description": "e.g. [\"TopModule.sv\", \"tb.sv\"]"},
                "top": {"type": "string", "default": "tb", "description": "top-level testbench module"},
                "timeout": {"type": "integer", "default": 20},
            },
            "required": ["files"],
        },
        simulate,
    ),
    Tool(
        "inspect_wave",
        "Query signal values from the last simulation's wave.vcd within a time window [start, end] (simulation time units).",
        {
            "type": "object",
            "properties": {
                "signals": {"type": "array", "items": {"type": "string"}, "description": "signal names, e.g. [\"clk\", \"q\"]"},
                "start": {"type": "integer"},
                "end": {"type": "integer"},
            },
            "required": ["signals", "start", "end"],
        },
        inspect_wave,
    ),
    Tool(
        "synthesize",
        "Synthesize the design with yosys to generic gates. Reports cell count (area proxy), logic depth (delay proxy) and latches.",
        {"type": "object", "properties": {"path": {"type": "string", "default": "TopModule.sv"}}},
        synthesize,
    ),
    Tool(
        "submit",
        "Submit the final design for hidden evaluation. This ENDS the task; only call it once you have verified the design.",
        {"type": "object", "properties": {"path": {"type": "string", "default": "TopModule.sv"}}},
        submit,
    ),
]
