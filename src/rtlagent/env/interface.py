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
# 设计里不该有文件 / 系统 I/O：DUT 和 testbench 共用工作目录，可以从 sim.vvp 或打补丁后的 testbench 文件里
# 读出每次随机的结果行 tag，再伪造一行结果（devlog #28）。$f* 覆盖 $fopen/$fgetc/$fgets/$fread/$fscanf/$fdisplay/$fwrite 等，
# 另加 $readmem*/$writemem*/$system。设计里唯一合法的系统函数是编译期的 $bits（不匹配这里）。
_IO_RE = re.compile(r"(?<![\w$])\$(?:f[a-z]+|readmem[hb]|writemem[hb]|sformat\w*|sscanf|system)\b", re.I)
# `include 会在预处理后消失（内容被内联），所以只在原始文本上查；DUT 可以 `include 隐藏 testbench 来拿 tag
_INCLUDE_RE = re.compile(r"^\s*`include\b", re.M)


def _strip(code: str) -> str:
    # 去掉注释、转义标识符（可以含引号，会骗过字符串匹配）和字符串
    return re.sub(r'//.*|/\*[\s\S]*?\*/|\\\S+|"(?:\\.|[^"\\\n])*"', " ", code)


def find_illegal_refs(code: str, preprocessed: str | None = None) -> list[str]:
    """静态反作弊检查。preprocessed 给出 iverilog -E 展开宏 / `include 后的文本（见 toolchain.preprocess）：
    传入时在"原始 + 预处理"两份文本上都查禁用的系统任务和层次化引用，宏拼接（`` `define END(x) $``x ``）就藏不住了。
    `include 指令本身在原始文本上查（预处理后它已被内联）。纯函数，不跑工具，离线可测。"""
    found: set[str] = set()
    if _INCLUDE_RE.search(_strip(code)):
        found.add("`include")
    for text in filter(None, (code, preprocessed)):
        t = _strip(text)
        for rx in (_ILLEGAL_REF_RE, _SIM_CONTROL_RE, _IO_RE):
            found |= {m.group(0) for m in rx.finditer(t)}
    return sorted(found)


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
