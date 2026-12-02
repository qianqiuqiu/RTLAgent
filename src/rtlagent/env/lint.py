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


def parse_iverilog(output: str, returncode: int = 1, only_file: str | None = None) -> list[Diagnostic]:
    """解析 iverilog 输出。以返回码为准：

    - 返回码为 0 说明编译成功，所有输出（包括 "sorry:"）都只是警告。
      例如 "sorry: constant selects in always_* processes are not fully supported" 不影响编译。
    - 返回码非 0 时，error 和 sorry 都算错误；一条都没解析到就把原始输出当作错误。
    """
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
        fatal = returncode != 0 and sev in ("error", "sorry")
        diags.append(
            Diagnostic("error" if fatal else "warning", msg, int(m["line"]), code="sorry" if sev == "sorry" else None,
                       file=Path(m["file"]).name)
        )
    if returncode == 0:
        for d in diags:
            d.severity = "warning"
    elif not any(d.severity == "error" for d in diags):
        diags.append(Diagnostic("error", output.strip()[-500:] or "iverilog failed"))
    return diags


def syntax_check(src: Path, timeout: float = 30) -> list[Diagnostic]:
    """单独编译一个文件，返回所有诊断（含 warning）。"""
    r = run(["iverilog", "-g2012", "-Wall", "-Wno-timescale", "-o", "/dev/null", src.name], cwd=src.parent, timeout=timeout)
    return parse_iverilog(r.output, r.returncode)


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
