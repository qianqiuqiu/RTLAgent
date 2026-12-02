"""记忆接口。

TODO(D4): 错误经验库 —— 任务结束时把 (失败类别, 根因, 修复方法) 提炼成经验，
新任务开始/遇到同类错误时按类别检索注入。用"有/无记忆"消融验证收益。
"""

from __future__ import annotations

from typing import Protocol


class Memory(Protocol):
    def recall(self, spec: str) -> str:
        """返回要注入到任务开头的经验文本（可为空）。"""
        ...

    def record(self, task_id: str, trajectory: list[dict], outcome: dict) -> None:
        """任务结束后写入经验。"""
        ...


class NoopMemory:
    def recall(self, spec: str) -> str:
        return ""

    def record(self, task_id: str, trajectory: list[dict], outcome: dict) -> None:
        pass
