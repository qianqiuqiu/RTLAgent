"""从模型回复里取出 RTL 代码块。single 评测、regrade 和 RL 奖励共用这一个实现，三处的判分口径才一致。"""

from __future__ import annotations

import re

_CODE_RE = re.compile(r"```(?:verilog|systemverilog|sv|v)?\s*\n(.*?)```", re.S | re.I)


def extract_code(text: str, top: str = "TopModule") -> str:
    blocks = _CODE_RE.findall(text or "")
    for b in blocks:
        if f"module {top}" in b:
            return b
    if blocks:
        return blocks[0]
    return text or ""
