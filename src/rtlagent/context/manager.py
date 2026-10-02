"""上下文管理。

当前实现（D1 基线）：
1. token 估算（优先用 API 返回的真实 usage 校准，否则按字符数估算）；
2. 旧工具输出折叠：只保留最近 keep_recent_tool_outputs 条工具结果的全文，更早的替换为一行摘要。
   RTL 调试里 agent 会反复 lint/simulate，旧日志几乎没有价值，却是 token 的大头。

TODO(D3): 代码版本折叠（同一文件多次 write 只保留最新）、超预算时 LLM 摘要 compaction。
"""

from __future__ import annotations

import copy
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


@dataclass
class ContextStats:
    # 累计值：每次 LLM 调用中被折叠的消息数与节省的字符数（即总 prompt 节省量）
    elisions: int = 0
    saved_chars: int = 0


class ContextManager:
    def __init__(self, cfg: ContextConfig | None = None):
        self.cfg = cfg or ContextConfig()
        self.stats = ContextStats()

    def prepare(self, messages: list[dict]) -> list[dict]:
        """返回发给模型的消息视图，不修改原始历史（原始历史完整写入轨迹，供训练使用）。"""
        if not self.cfg.elide_old_tool_outputs:
            return messages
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
