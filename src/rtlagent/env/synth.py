"""yosys 通用综合，提取面积/逻辑深度近似指标。

没有工艺库时：面积 ≈ 映射到基础门后的单元数；关键路径 ≈ 寄存器间最长组合路径（yosys ltp -noff）。
后续接入 liberty + OpenSTA 时，只需替换本模块并保持 PPA 结构不变。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .toolchain import run, to_verilog
from .types import PPA

_LTP_RE = re.compile(r"Longest topological path in \S+ \(length=(\d+)\)")


@dataclass
class SynthResult:
    ok: bool
    ppa: PPA | None = None
    error: str | None = None


def synthesize(src: Path, top: str, timeout: float = 120) -> SynthResult:
    stat = src.parent / f".{top}_stat.json"
    v = to_verilog(src)
    script = (
        f"read_verilog -sv {v.name}; synth -top {top} -flatten; "
        "abc -g AND,NAND,OR,NOR,XOR,XNOR,MUX; opt_clean; "
        f"tee -q -o {stat.name} stat -json; ltp -noff"
    )
    r = run(["yosys", "-p", script], cwd=src.parent, timeout=timeout)
    if r.timed_out:
        return SynthResult(False, error="synthesis timed out")
    if r.returncode != 0 or not stat.exists():
        errs = [ln.strip() for ln in r.output.splitlines() if "ERROR" in ln or "error" in ln.lower()]
        return SynthResult(False, error="\n".join(errs[-5:]) or r.output[-500:])
    mods = json.loads(stat.read_text()).get("modules", {})
    mod = mods.get("\\" + top) or mods.get(top) or next(iter(mods.values()), {})
    m = _LTP_RE.search(r.output)
    return SynthResult(
        True,
        PPA(
            cells=int(mod.get("num_cells", 0)),
            depth=int(m[1]) if m else 0,
            cell_breakdown={k: int(v) for k, v in mod.get("num_cells_by_type", {}).items()},
        ),
    )
