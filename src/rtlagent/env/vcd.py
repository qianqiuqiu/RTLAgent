"""极简 VCD 解析：按信号名和时间窗口查询，供 agent 定位首个出错周期附近的波形。

VCD 文件可能有几 MB，绝不能整体塞进上下文；只返回窗口内的变化点。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class VCD:
    signals: dict[str, str] = field(default_factory=dict)        # 层次化名字 -> id code
    widths: dict[str, int] = field(default_factory=dict)
    changes: dict[str, list[tuple[int, str]]] = field(default_factory=dict)  # id -> [(time, value)]
    end_time: int = 0


def parse_vcd(path: Path) -> VCD:
    vcd = VCD()
    scope: list[str] = []
    t = 0
    in_header = True
    with open(path, errors="replace") as f:
        for line in f:
            tok = line.split()
            if not tok:
                continue
            if in_header:
                if tok[0] == "$scope":
                    scope.append(tok[2])
                elif tok[0] == "$upscope":
                    scope.pop()
                elif tok[0] == "$var":
                    width, code, name = int(tok[2]), tok[3], tok[4]
                    full = ".".join(scope + [name])
                    vcd.signals[full] = code
                    vcd.widths[full] = width
                    vcd.changes.setdefault(code, [])
                elif tok[0] == "$enddefinitions":
                    in_header = False
                continue
            s = line.strip()
            c = s[0]
            if c == "#":
                t = int(s[1:])
                vcd.end_time = t
            elif c in "bBrR":
                val, code = s[1:].split(None, 1)
                vcd.changes.setdefault(code, []).append((t, val))
            elif c in "01xXzZ" and len(s) > 1:
                vcd.changes.setdefault(s[1:], []).append((t, c))
            # 其余（$dumpvars / $end / $comment）忽略
    return vcd


def _fmt(val: str, width: int) -> str:
    if width == 1 or any(ch in val for ch in "xXzZ"):
        return val
    return f"{width}'h{int(val, 2):x}"


def query(vcd: VCD, names: list[str], start: int, end: int, max_rows: int = 60) -> str:
    resolved: list[tuple[str, str]] = []
    unknown = []
    for n in names:
        hits = [full for full in vcd.signals if full == n or full.endswith("." + n)]
        if not hits:
            unknown.append(n)
        resolved += [(h, vcd.signals[h]) for h in hits[:3]]
    lines = []
    if unknown:
        avail = ", ".join(sorted(vcd.signals)[:40])
        lines.append(f"unknown signals: {unknown}. available: {avail}")
    if not resolved:
        return "\n".join(lines)
    # 窗口内所有变化时间点 + 起点
    times = sorted({start} | {tt for _, code in resolved for tt, _ in vcd.changes.get(code, []) if start <= tt <= end})
    truncated = len(times) > max_rows
    times = times[:max_rows]
    lines.append("time | " + " | ".join(full for full, _ in resolved))
    for tt in times:
        row = []
        for full, code in resolved:
            val = "x"
            for ct, cv in vcd.changes.get(code, []):
                if ct > tt:
                    break
                val = cv
            row.append(_fmt(val, vcd.widths[full]))
        lines.append(f"{tt} | " + " | ".join(row))
    if truncated:
        lines.append(f"... truncated at {max_rows} rows; narrow the time window")
    return "\n".join(lines)
