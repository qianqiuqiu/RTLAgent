"""上下文管理。

当前实现（D1 基线）：
1. token 估算（优先用 API 返回的真实 usage 校准，否则按字符数估算）；
2. 旧工具输出折叠：只保留最近 keep_recent_tool_outputs 条工具结果的全文，更早的替换为一行摘要。
   RTL 调试里 agent 会反复 lint/simulate，旧日志几乎没有价值，却是 token 的大头。

3. 代码版本折叠：同一文件被 write_file 整份重写后，旧版本的内容在视图里替换成一行说明。
   轨迹分析（devlog #11）显示，反复重写 testbench 是 prompt token 的大头。
   只折叠"之后还有一次 write_file"的版本；之后只有 edit_file 时，最近一次 write 是 edit 的基础，必须保留。

TODO(D3): 超预算时 LLM 摘要 compaction。
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass


def estimate_tokens(messages: list[dict]) -> int:
    # 粗估：英文/代码约 3.5 字符一个 token，中文约 1.5；这里取保守值 3
    chars = 0
    for m in messages:
        chars += len(m.get("content") or "")
        for c in m.get("tool_calls") or []:
            chars += len(c["function"]["arguments"])
    return chars // 3


@dataclass
class ContextConfig:
    max_tool_output_chars: int = 4000      # 单条工具输出上限（工具层压缩后仍超出则截断）
    keep_recent_tool_outputs: int = 6      # 最近 N 条工具结果保留全文
    elide_old_tool_outputs: bool = True    # 消融开关
    fold_superseded_writes: bool = True    # 消融开关


@dataclass
class ContextStats:
    # 累计值：每次 LLM 调用中被折叠的消息数与节省的字符数（即总 prompt 节省量）
    elisions: int = 0
    folded_writes: int = 0
    saved_chars: int = 0


class ContextManager:
    def __init__(self, cfg: ContextConfig | None = None):
        self.cfg = cfg or ContextConfig()
        self.stats = ContextStats()

    def prepare(self, messages: list[dict]) -> list[dict]:
        """返回发给模型的消息视图，不修改原始历史（原始历史完整写入轨迹，供训练使用）。"""
        view = self._fold_superseded_writes(messages) if self.cfg.fold_superseded_writes else messages
        if self.cfg.elide_old_tool_outputs:
            view = self._elide_old_tool_outputs(view)
        return view

    def _fold_superseded_writes(self, messages: list[dict]) -> list[dict]:
        # 找出每个路径最后一次 write_file 所在的位置
        writes: list[tuple[int, int, str]] = []  # (消息下标, tool_call 下标, path)
        for i, m in enumerate(messages):
            for j, c in enumerate(m.get("tool_calls") or []):
                if c["function"]["name"] != "write_file":
                    continue
                try:
                    path = json.loads(c["function"]["arguments"]).get("path")
                except (ValueError, AttributeError):
                    continue
                if path:
                    writes.append((i, j, os.path.normpath(path)))
        last = {path: (i, j) for i, j, path in writes}
        stale = [(i, j, path) for i, j, path in writes if last[path] != (i, j)]
        if not stale:
            return messages
        view = copy.copy(messages)
        for i, j, path in stale:
            m = view[i]
            if m is messages[i]:  # 首次修改这条消息时复制，避免改到原始历史
                m = {**m, "tool_calls": [dict(c, function=dict(c["function"])) for c in m["tool_calls"]]}
                view[i] = m
            fn = m["tool_calls"][j]["function"]
            args = json.loads(fn["arguments"])
            content = args.get("content") or ""
            if len(content) <= 200:
                continue
            args["content"] = f"[superseded version of {path}, {content.count(chr(10)) + 1} lines; a later write replaced it]"
            fn["arguments"] = json.dumps(args, ensure_ascii=False)
            self.stats.folded_writes += 1
            self.stats.saved_chars += len(content) - len(args["content"])
        return view

    def _elide_old_tool_outputs(self, messages: list[dict]) -> list[dict]:
        tool_idx = [i for i, m in enumerate(messages) if m["role"] == "tool"]
        old = tool_idx[: max(0, len(tool_idx) - self.cfg.keep_recent_tool_outputs)]
        if not old:
            return messages
        view = copy.copy(messages)
        for i in old:
            m = messages[i]
            content = m.get("content") or ""
            if len(content) <= 200:
                continue
            first = content.splitlines()[0][:150]
            view[i] = {**m, "content": f"[earlier tool output elided, {len(content)} chars] {first}"}
            self.stats.elisions += 1
            self.stats.saved_chars += len(content) - len(view[i]["content"])
        return view
