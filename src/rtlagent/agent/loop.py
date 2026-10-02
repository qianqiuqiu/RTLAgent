"""Agent 主循环：模型 → 工具调用 → 观察 → ... → submit。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from ..context import ContextManager, estimate_tokens, truncate_middle
from ..env import RTLEnv, StepResult
from ..llm.client import ChatModel
from ..memory import Memory, NoopMemory
from ..session import Recorder
from ..tasks import Task
from ..tools import ToolContext, ToolRegistry, default_registry
from . import prompts


@dataclass
class AgentConfig:
    max_turns: int = 30
    max_no_tool_nudges: int = 2
    auto_submit_on_exhaust: bool = True   # 轮数耗尽时自动提交 TopModule.sv（评测口径需在报告里说明）


@dataclass
class AgentResult:
    task_id: str
    result: StepResult | None
    stop_reason: str            # submitted | auto_submitted | max_turns | no_design | error
    turns: int
    tool_calls: dict[str, int] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "stop_reason": self.stop_reason,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "elapsed": round(self.elapsed, 2),
            "error": self.error,
            "result": self.result.to_dict() if self.result else None,
        }


class Agent:
    def __init__(
        self,
        llm: ChatModel,
        *,
        tools: ToolRegistry | None = None,
        context: ContextManager | None = None,
        memory: Memory | None = None,
        cfg: AgentConfig | None = None,
    ):
        self.llm = llm
        self.tools = tools or default_registry()
        self.context = context or ContextManager()
        self.memory = memory or NoopMemory()
        self.cfg = cfg or AgentConfig()

    def run(self, task: Task, workspace: Path, env: RTLEnv | None = None, recorder: Recorder | None = None) -> AgentResult:
        workspace.mkdir(parents=True, exist_ok=True)
        rec = recorder or Recorder(None)
        env = env or RTLEnv(task)
        ctx = ToolContext(workspace=workspace, task=task, env=env)
        t0 = time.time()
        res = AgentResult(task.id, None, "max_turns", 0)

        lessons = self.memory.recall(task.spec)
        memory_block = prompts.MEMORY_TEMPLATE.format(lessons=lessons) if lessons else ""
        messages: list[dict] = [
            {"role": "system", "content": prompts.SYSTEM_PROMPT},
            {"role": "user", "content": prompts.TASK_TEMPLATE.format(spec=task.spec.strip(), memory=memory_block)},
        ]
        rec.log("start", task_id=task.id, tools=self.tools.names())
        for m in messages:
            rec.log("message", message=m)

        nudges = 0
        schemas = self.tools.schemas()
        try:
            for turn in range(1, self.cfg.max_turns + 1):
                res.turns = turn
                view = self.context.prepare(messages)
                resp = self.llm.chat(view, schemas)
                res.prompt_tokens += resp.prompt_tokens
                res.completion_tokens += resp.completion_tokens
                rec.log(
                    "llm",
                    turn=turn,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    est_view_tokens=estimate_tokens(view),
                    finish_reason=resp.finish_reason,
                    reasoning_chars=len(resp.reasoning or ""),
                    reasoning=resp.reasoning,
                )
                assistant = resp.to_message()
                messages.append(assistant)
                rec.log("message", message=assistant)

                if not resp.tool_calls:
                    if nudges >= self.cfg.max_no_tool_nudges:
                        res.stop_reason = "no_tool_calls"
                        break
                    nudges += 1
                    nudge = {"role": "user", "content": prompts.NO_TOOL_NUDGE}
                    messages.append(nudge)
                    rec.log("message", message=nudge)
                    continue

                done = False
                for call in resp.tool_calls:
                    res.tool_calls[call.name] = res.tool_calls.get(call.name, 0) + 1
                    if done:  # submit 之后同一轮的其它调用不再执行，但要回填结果保持消息配对
                        out_content, is_error, data = "skipped: task already submitted", True, None
                    else:
                        out = self.tools.call(ctx, call.name, call.arguments)
                        out_content, is_error, data = out.content, out.is_error, out.data
                        done = out.terminal
                    content = truncate_middle(out_content, self.context.cfg.max_tool_output_chars)
                    tool_msg = {"role": "tool", "tool_call_id": call.id, "content": content}
                    messages.append(tool_msg)
                    rec.log("tool", turn=turn, name=call.name, arguments=call.arguments, is_error=is_error, data=data)
                    rec.log("message", message=tool_msg)
                if done:
                    res.stop_reason = "submitted"
                    break
        except Exception as e:  # LLM 调用失败等
            res.stop_reason = "error"
            res.error = f"{type(e).__name__}: {e}"
            rec.log("error", error=res.error)

        if ctx.submitted is None and self.cfg.auto_submit_on_exhaust and res.stop_reason != "error":
            design = workspace / "TopModule.sv"
            if design.is_file():
                ctx.submitted = env.step(design.read_text())
                res.stop_reason = "auto_submitted"
            else:
                res.stop_reason = "no_design"

        res.result = ctx.submitted
        res.elapsed = time.time() - t0
        outcome = res.to_dict()
        rec.log("end", **outcome, context_stats=vars(self.context.stats))
        self.memory.record(task.id, messages, outcome)
        return res
