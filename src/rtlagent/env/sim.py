"""iverilog 编译 + vvp 仿真，以及 VerilogEval testbench 输出解析。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .lint import parse_iverilog
from .toolchain import run
from .types import Diagnostic

# 与 VerilogEval 官方 Makefile 保持一致
IVERILOG_FLAGS = ["-Wall", "-Winfloop", "-Wno-timescale", "-g2012"]

_MISMATCH_RE = r"^{tag}Mismatches: (\d+) in (\d+) samples"
_HINT_RE = r"^{tag}Hint: Output '(\w+)' has (\d+) mismatches\. First mismatch occurred at time (\d+)\."


@dataclass
class SimResult:
    compile_ok: bool
    compile_diags: list[Diagnostic] = field(default_factory=list)
    timed_out: bool = False
    stdout: str = ""


def compile_and_run(sources: list[Path], top: str, workdir: Path, timeout: float = 30, vcd: bool = True) -> SimResult:
    srcs = [str(s) for s in sources]
    c = run(["iverilog", *IVERILOG_FLAGS, "-s", top, "-o", "sim.vvp", *srcs], cwd=workdir, timeout=60)
    diags = parse_iverilog(c.output, c.returncode)
    if c.returncode != 0:
        return SimResult(False, diags)
    r = run(["vvp", "-n", "sim.vvp"] + ([] if vcd else ["-none"]), cwd=workdir, timeout=timeout)
    # 只把"进程被杀"视为超时。testbench 自带的 TIMEOUT（仿真到 1e6 ps 上限）在若干题上
    # 连参考实现都会触发，此时统计信息仍然有效，交给 Mismatches 行判定（与官方脚本不同，见 devlog）。
    return SimResult(True, diags, r.timed_out, r.stdout)


@dataclass
class VerilogEvalOutcome:
    mismatches: int | None
    samples: int | None
    output_hints: dict[str, str]


def parse_verilog_eval(stdout: str, tag: str = "") -> VerilogEvalOutcome:
    """tag：判分时给官方 testbench 的结果行加的随机前缀（见 rtl_env.patch_testbench），只认带前缀的行，
    这样 DUT 自己 $display 一行假的 "Mismatches: 0 in N samples" 不会被当成结果（devlog #18）。"""
    prefix = re.escape(f"{tag} ") if tag else ""
    m = re.search(_MISMATCH_RE.format(tag=prefix), stdout, re.M)
    hints = {
        name: f"{n} mismatches, first at time {t}"
        for name, n, t in re.findall(_HINT_RE.format(tag=prefix), stdout, re.M)
        if int(n) > 0
    }
    if not m:
        return VerilogEvalOutcome(None, None, hints)
    return VerilogEvalOutcome(int(m[1]), int(m[2]), hints)
