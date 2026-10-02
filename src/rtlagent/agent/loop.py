"""Agent 主循环：模型 → 工具调用 → 观察 → ... → submit。"""

from __future__ import annotations

import re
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
from .crosscheck import MODEL_TOP, SpecOracle


SUBMITTED_FILE = "submitted.sv"  # 运行结束后写入，agent 看不到


@dataclass
class AgentConfig:
    max_turns: int = 30
    max_no_tool_nudges: int = 2
    auto_submit_on_exhaust: bool = True   # 轮数耗尽时自动提交（评测口径需在报告里说明）
    prefer_verified_on_exhaust: bool = True  # 自动提交时，最新版本没通过自测就交最后一次通过的快照
    budget_warning_turns: int = 5         # 剩余这么多轮时提醒 agent 收尾（0 关闭）
    prompt_variant: str = "v5"            # v2 旧版；v3 测试先行；v4 激励/时序规范；v5 规格示例作字面期望值（devlog #13-15）
    cross_check: bool = False            # 独立参考模型：另一次 LLM 调用只看规格写 SpecModel，提交前对拍（devlog #17）
    tb_independence_check: bool = True    # testbench 读 DUT 内部信号时，自测通过不算数（devlog #13）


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
    info: dict = field(default_factory=dict)   # 分析用的附加信息（如独立参考模型的状态），不影响判分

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
            **({"info": self.info} if self.info else {}),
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
        ctx.extra["check_tb_independence"] = self.cfg.tb_independence_check
        t0 = time.time()
        res = AgentResult(task.id, None, "max_turns", 0)

        lessons = self.memory.recall(task.spec)
        memory_block = prompts.MEMORY_TEMPLATE.format(lessons=lessons) if lessons else ""
        messages: list[dict] = [
            {"role": "system", "content": prompts.SYSTEM_PROMPTS[self.cfg.prompt_variant]},
            {"role": "user", "content": prompts.TASK_TEMPLATE.format(spec=task.spec.strip(), memory=memory_block)},
        ]
        rec.log("start", task_id=task.id, tools=self.tools.names())
        for m in messages:
            rec.log("message", message=m)

        oracle = None
        nudges = 0
        warned = False
        schemas = self.tools.schemas()
        try:
            if self.cfg.cross_check:
                oracle = SpecOracle.build(self.llm, task)
                res.prompt_tokens += oracle.prompt_tokens
                res.completion_tokens += oracle.completion_tokens
                ctx.extra["spec_oracle"] = oracle
                # 不进 agent 的消息历史；轨迹里单独记录，便于分析第二遍阅读本身对不对
                rec.log("spec_model", status=oracle.status, detail=oracle.detail, code=oracle.code,
                        prompt_tokens=oracle.prompt_tokens, completion_tokens=oracle.completion_tokens)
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
                left = self.cfg.max_turns - turn
                if self.cfg.budget_warning_turns and left == self.cfg.budget_warning_turns and not warned:
                    warned = True
                    note = {"role": "user", "content": prompts.BUDGET_WARNING.format(left=left)}
                    messages.append(note)
                    rec.log("message", message=note)
        except Exception as e:  # LLM 调用失败等
            res.stop_reason = "error"
            res.error = f"{type(e).__name__}: {e}"
            rec.log("error", error=res.error)

        if ctx.submitted is None and self.cfg.auto_submit_on_exhaust and res.stop_reason != "error":
            design = workspace / f"{task.top}.sv"
            current = design.read_text() if design.is_file() else None
            if (
                self.cfg.prefer_verified_on_exhaust
                and ctx.verified_code is not None
                and current != ctx.verified_code
            ):
                # 最新版本没通过自测（常见于"通过后继续乱改"），交最后一次通过的版本
                ctx.submitted = env.step(ctx.verified_code)
                ctx.extra["submitted_code"] = ctx.verified_code
                res.stop_reason = "auto_submitted_verified"
            elif current is not None:
                ctx.submitted = env.step(current)
                ctx.extra["submitted_code"] = current
                res.stop_reason = "auto_submitted"
            else:
                res.stop_reason = "no_design"

        res.result = ctx.submitted
        if ctx.extra.get("submitted_code") is not None:
            # 真正被判分的代码（自动提交快照时不是工作区里最新的 TopModule.sv），regrade 用它
            (workspace / SUBMITTED_FILE).write_text(ctx.extra["submitted_code"])
        if oracle is not None:
            res.info["spec_model"] = oracle.status
            if oracle.code and oracle.status == "ok":
                # 只用于分析（参考模型本身能不能过隐藏测试），不回传给 agent
                graded = RTLEnv(task, with_synth=False).step(re.sub(rf"\b{MODEL_TOP}\b", task.top, oracle.code))
                res.info["spec_model_pass"] = graded.functional_pass
                rec.log("spec_model_graded", failure=graded.failure.value, hints=graded.output_hints)
            res.info["cross_checks"] = [
                {k: v for k, v in c.items() if k != "report"} for c in ctx.extra.get("cross_checks", [])
            ]
        res.elapsed = time.time() - t0
        outcome = res.to_dict()
        rec.log("end", **outcome, context_stats=vars(self.context.stats))
        self.memory.record(task.id, messages, outcome)
        return res
