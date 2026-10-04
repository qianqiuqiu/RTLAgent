"""端口一致性检查：用 yosys 抽取模块端口，与参考模型对比。

作用：(1) 给 agent 精确的接口错误反馈；(2) 作为结构奖励，抑制"改端口骗过测试"的行为。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .toolchain import run, to_verilog

Ports = dict[str, tuple[str, int]]  # name -> (direction, width)

# DUT 中出现这些层次化引用，说明在偷看 testbench / 参考模型
_ILLEGAL_REF_RE = re.compile(r"\b(?:tb|good1|stim1|top_module1)\s*\.\s*\w+|\bmodule\s+(?:RefModule|tb|stimulus_gen)\b")
# 设计里不该有结束仿真的系统任务：提前 $finish 会让隐藏 testbench 打印 "Mismatches: 0 in 0 samples"（devlog #18）
_SIM_CONTROL_RE = re.compile(r"(?<![\w$])\$(?:finish\w*|stop|fatal|exit)\b")


def find_illegal_refs(code: str) -> list[str]:
    # 去掉注释、转义标识符（可以含引号，会骗过字符串匹配）和字符串
    code = re.sub(r'//.*|/\*[\s\S]*?\*/|\\\S+|"(?:\\.|[^"\\\n])*"', " ", code)
    found = [m.group(0) for m in _ILLEGAL_REF_RE.finditer(code)] + [m.group(0) for m in _SIM_CONTROL_RE.finditer(code)]
    return sorted(set(found))


def extract_ports(src: Path, top: str, timeout: float = 60) -> Ports | None:
    """失败（如 yosys 不支持某些 SV 语法）返回 None，调用方应跳过检查而非判错。"""
    out = src.parent / f".{top}_ports.json"
    v = to_verilog(src)
    r = run(
        ["yosys", "-q", "-p", f"read_verilog -sv {v.name}; hierarchy -top {top}; proc; write_json {out.name}"],
        cwd=src.parent,
        timeout=timeout,
    )
    if r.returncode != 0 or not out.exists():
        return None
    data = json.loads(out.read_text())
    mods = data.get("modules", {})
    mod = mods.get(top) or mods.get("\\" + top)
    if mod is None:
        return None
    return {name: (p["direction"], len(p["bits"])) for name, p in mod.get("ports", {}).items()}


def diff_ports(expected: Ports, actual: Ports) -> list[str]:
    problems = []
    for name, (d, w) in expected.items():
        if name not in actual:
            problems.append(f"missing port '{name}' ({d}, {w} bits)")
        elif actual[name] != (d, w):
            ad, aw = actual[name]
            problems.append(f"port '{name}': expected {d} [{w} bits], got {ad} [{aw} bits]")
    for name in actual.keys() - expected.keys():
        problems.append(f"unexpected extra port '{name}'")
    return problems
