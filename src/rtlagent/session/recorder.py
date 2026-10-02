"""轨迹记录：每个事件一行 JSON。完整保存原始消息（未经上下文折叠），便于回放与导出训练数据。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class Recorder:
    def __init__(self, path: Path | None):
        self.path = path
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(path, "a", encoding="utf-8")
        else:
            self._f = None

    def log(self, event: str, **data: Any) -> None:
        if self._f:
            self._f.write(json.dumps({"ts": time.time(), "event": event, **data}, ensure_ascii=False, default=str) + "\n")
            self._f.flush()

    def close(self) -> None:
        if self._f:
            self._f.close()
            self._f = None


def load(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
