"""外部 EDA 工具的子进程封装。"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

REQUIRED_TOOLS = ("iverilog", "vvp", "verilator", "yosys")
OPTIONAL_TOOLS = ("sv2v",)  # 缺失时 to_verilog 会退回轻量改写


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


def preprocess(code: str, timeout: float = 30) -> str | None:
    """用 iverilog -E 展开宏和 `include，返回预处理后的文本。

    静态反作弊检查在这份文本上再查一遍，宏拼接（`` `define END(x) $``x ``）就藏不住被禁的名字了。
    失败（含 `include 指向不存在的文件、语法太坏无法预处理）返回 None，调用方退回到只查原始文本（devlog #28）。"""
    d = Path(tempfile.mkdtemp(prefix="iv_pp_"))
    try:
        src = d / "pp_in.sv"
        src.write_text(code)
        out = d / "pp_out.v"
        r = run(["iverilog", "-E", "-g2012", "-o", out.name, src.name], cwd=d, timeout=timeout)
        return out.read_text() if r.returncode == 0 and out.exists() else None
    finally:
        shutil.rmtree(d, ignore_errors=True)


def to_verilog(src: Path, timeout: float = 30) -> Path:
    """yosys 对 SystemVerilog 支持有限（如 enum 类型转换），先用 sv2v 转成 Verilog-2005。

    没有 sv2v 或转换失败时退回轻量改写：always_comb 换成 always @*。否则 yosys 遇到
    always_comb 中不完整的 case 会直接报 "Latch inferred" 错误，而不是推断出 latch。
    """
    out = src.with_suffix(".sv2v.v")
    if shutil.which("sv2v") is not None:
        r = run(["sv2v", src.name], cwd=src.parent, timeout=timeout)
        if r.returncode == 0:
            out.write_text(r.stdout)
            return out
    text = src.read_text()
    patched = re.sub(r"\balways_comb\b", "always @*", text)
    if patched == text:
        return src
    out.write_text(patched)
    return out
