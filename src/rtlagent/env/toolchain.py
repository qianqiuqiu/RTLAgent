"""外部 EDA 工具的子进程封装。"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

REQUIRED_TOOLS = ("iverilog", "vvp", "verilator", "yosys", "sv2v")


@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def output(self) -> str:
        return self.stdout + self.stderr


def run(cmd: list[str], cwd: Path, timeout: float = 60) -> CmdResult:
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, errors="replace")
        return CmdResult(p.returncode, p.stdout, p.stderr)
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return CmdResult(-1, out, err, timed_out=True)


def missing_tools() -> list[str]:
    return [t for t in REQUIRED_TOOLS if shutil.which(t) is None]


def to_verilog(src: Path, timeout: float = 30) -> Path:
    """yosys 对 SystemVerilog 支持有限（如 enum 类型转换），先用 sv2v 转成 Verilog-2005。

    sv2v 不可用或转换失败时退回原文件，让 yosys 直接 read_verilog -sv。
    """
    if shutil.which("sv2v") is None:
        return src
    out = src.with_suffix(".sv2v.v")
    r = run(["sv2v", src.name], cwd=src.parent, timeout=timeout)
    if r.returncode != 0:
        return src
    out.write_text(r.stdout)
    return out
