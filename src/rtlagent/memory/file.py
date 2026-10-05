"""错误经验库（D4）：一个 JSON 文件，最多 N 条通用经验，recall 时全部注入，不做检索。

评测必须用 frozen=True：loop.py 每题结束都会把带隐藏判分结果的 outcome 交给 record，
冻结后 record 不写文件，经验文件在评测前后逐字节相同。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

MAX_ITEMS = 10
# 规则 1：经验里不能出现题号（评测集题号形如 Prob034 / Prob034_dff8）
_TASK_ID = re.compile(r"\bProb\d+", re.IGNORECASE)

Distill = Callable[[str, list[dict], dict], "str | None"]


class FileMemory:
    def __init__(
        self,
        path: str | Path,
        *,
        frozen: bool = False,
        max_items: int = MAX_ITEMS,
        distill: Distill | None = None,
    ):
        self.path = Path(path)
        self.frozen = frozen
        self.max_items = max_items
        self.distill = distill

    def items(self) -> list[str]:
        if not self.path.exists():
            return []
        data = json.loads(self.path.read_text())
        return [str(x) for x in data][: self.max_items]

    def recall(self, spec: str) -> str:
        return "\n".join(f"- {x}" for x in self.items())

    def add(self, lesson: str) -> None:
        """追加一条经验；超过上限时丢弃最旧的。冻结时抛错，题号会被拒绝。"""
        if self.frozen:
            raise RuntimeError("FileMemory is frozen")
        lesson = lesson.strip()
        if not lesson:
            return
        if _TASK_ID.search(lesson):
            raise ValueError(f"lesson mentions a task id: {lesson!r}")
        items = [x for x in self.items() if x != lesson] + [lesson]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(items[-self.max_items :], ensure_ascii=False, indent=2) + "\n")

    def record(self, task_id: str, trajectory: list[dict], outcome: dict) -> None:
        if self.frozen or self.distill is None:
            return
        lesson = self.distill(task_id, trajectory, outcome)
        if lesson:
            self.add(lesson)
