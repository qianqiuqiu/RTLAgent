"""语法检查 (iverilog) 与 lint (verilator)，输出结构化诊断。"""

from __future__ import annotations

import re
from pathlib import Path

from .toolchain import run
from .types import Diagnostic

# iverilog: "dut.sv:12: syntax error" / "dut.sv:12: error: Unknown module type: foo"
_IV_RE = re.compile(r"^(?P<file>[^:\s]+):(?P<line>\d+):\s*(?:(?P<sev>error|warning|sorry):\s*)?(?P<msg>.*)$")
# verilator: "%Warning-WIDTHEXPAND: dut.sv:10:17: Operator ADD ..."
_VL_RE = re.compile(
    r"^%(?P<sev>Error|Warning)(?:-(?P<code>[A-Z0-9_]+))?:\s*(?:(?P<file>[^:\s]+):(?P<line>\d+):(?:\d+:)?\s*)?(?P<msg>.*)$"
)


def parse_iverilog(output: str, only_file: str | None = None) -> list[Diagnostic]:
    diags = []
    for raw in output.splitlines():
        m = _IV_RE.match(raw.strip())
        if not m:
            if "error" in raw.lower() and "I give up" not in raw:
                diags.append(Diagnostic("error", raw.strip()))
            continue
        if only_file and Path(m["file"]).name != only_file:
            continue
        msg = m["msg"].strip()
        sev = m["sev"] or ("error" if "error" in msg.lower() else "warning")
        diags.append(
            Diagnostic("error" if sev in ("error", "sorry") else "warning", msg, int(m["line"]), file=Path(m["file"]).name)
        )
    return diags


def syntax_check(src: Path, timeout: float = 30) -> list[Diagnostic]:
    """单独编译一个文件，返回所有诊断（含 warning）。"""
    r = run(["iverilog", "-g2012", "-Wall", "-Wno-timescale", "-o", "/dev/null", src.name], cwd=src.parent, timeout=timeout)
    diags = parse_iverilog(r.output)
    if r.returncode != 0 and not any(d.severity == "error" for d in diags):
        diags.append(Diagnostic("error", r.output.strip()[-500:] or "iverilog failed"))
    return diags


def verilator_lint(src: Path, top: str | None = None, timeout: float = 30) -> list[Diagnostic]:
    cmd = ["verilator", "--lint-only", "-Wall", "-Wno-DECLFILENAME", "-Wno-fatal", src.name]
    if top:
        cmd += ["--top-module", top]
    r = run(cmd, cwd=src.parent, timeout=timeout)
    diags = []
    for raw in r.output.splitlines():
        m = _VL_RE.match(raw.strip())
        if not m or m["msg"].startswith("Exiting due to"):
            continue
        diags.append(
            Diagnostic(
                "error" if m["sev"] == "Error" else "warning",
                m["msg"].strip(),
                int(m["line"]) if m["line"] else None,
                m["code"],
                Path(m["file"]).name if m["file"] else None,
            )
        )
    return diags
