"""工具输出压缩：长日志只保留对调试有用的部分。"""

from __future__ import annotations

import re

_KEY_LINE_RE = re.compile(r"error|mismatch|fail|assert|expected|got|timeout|warning|pass", re.I)


def truncate_middle(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars * 2 // 3
    tail = max_chars - head
    omitted = text[head : len(text) - tail].count("\n")
    return f"{text[:head]}\n... [{omitted} lines omitted] ...\n{text[-tail:]}"


def compress_log(text: str, max_chars: int = 3000, max_key_lines: int = 30) -> str:
    """仿真日志压缩：先放关键行（错误/不匹配/断言，去重），再放头尾上下文。"""
    if len(text) <= max_chars:
        return text
    seen, key = set(), []
    for ln in text.splitlines():
        s = ln.strip()
        if s and _KEY_LINE_RE.search(s) and s not in seen:
            seen.add(s)
            key.append(s)
    parts = []
    if key:
        shown = key[:max_key_lines]
        more = f" (+{len(key) - len(shown)} more)" if len(key) > len(shown) else ""
        parts.append(f"[key lines{more}]\n" + "\n".join(shown))
    budget = max(500, max_chars - sum(len(p) for p in parts))
    parts.append("[raw log, truncated]\n" + truncate_middle(text, budget))
    return "\n".join(parts)
