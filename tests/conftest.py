from __future__ import annotations

import json
from itertools import count

import pytest

from rtlagent.env import missing_tools
from rtlagent.llm.client import LLMResponse, ToolCall, UsageStats
from rtlagent.tasks import load_tasks
from rtlagent.tasks.verilog_eval import DEFAULT_ROOT

needs_eda = pytest.mark.skipif(bool(missing_tools()), reason=f"missing EDA tools: {missing_tools()}")
needs_data = pytest.mark.skipif(not DEFAULT_ROOT.exists(), reason="run scripts/fetch_verilog_eval.sh")


@pytest.fixture
def task():
    return load_tasks(ids=["Prob034"])[0]  # 8-bit DFF


class ScriptedLLM:
    """按预设脚本返回的假模型，用来离线测试 agent 主循环。脚本项: str(纯文本) 或 [(tool, args), ...]。"""

    def __init__(self, script):
        self.script = list(script)
        self.usage = UsageStats()
        self.seen: list[list[dict]] = []
        self.extra_bodies: list[dict | None] = []
        self._ids = count()

    def chat(self, messages, tools=None, extra_body=None):
        self.seen.append(list(messages))  # 存快照，主循环会继续追加
        self.extra_bodies.append(extra_body)
        step = self.script.pop(0) if self.script else "done"
        if isinstance(step, str):
            r = LLMResponse(step, [], "stop", 10, 5)
        else:
            calls = [ToolCall(f"call_{next(self._ids)}", n, json.dumps(a)) for n, a in step]
            r = LLMResponse(None, calls, "tool_calls", 10, 5)
        self.usage.add(r)
        return r
