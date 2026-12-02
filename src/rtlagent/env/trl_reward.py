"""TRL / GRPO 的奖励函数：模型回复 → 抽代码块 → RTLEnv.step → reward。

用法（TRL 会把数据集里的其它列原样传进来，所以数据集要有 task_id 这一列）:

    from rtlagent.env.trl_reward import reward_fn
    GRPOTrainer(model=..., reward_funcs=reward_fn, train_dataset=ds, ...)   # ds 的列: prompt, task_id

reward_fn(completions, task_id, **kw) -> list[float]。completions 可以是字符串列表，也可以是对话格式
（每条是 [{"role": "assistant", "content": ...}]），取最后一条 assistant 消息。

设计要点：
- 判分在独立进程里跑（RTLEnv.step 要起 iverilog / yosys 子进程，单次 0.3s 量级）。用 spawn 而不是 fork：
  TRL 进程里通常已经初始化了 CUDA，fork 之后子进程用 CUDA 会出错。
- 每个工作进程缓存 RTLEnv（参考实现的端口和 PPA 只算一次）。
- 代码块的抽取和评测共用 env.codeblock.extract_code，没有代码块就把整段回复当代码，一般会得 0 分。
- task_id 不存在是配置错误，直接抛 KeyError。判分基础设施出错（工作进程崩溃、超时）返回 0.0 并计数，
  不让一次偶发故障中断几个小时的训练；调用方可以读 scorer.infra_failures 看有没有发生。
"""

from __future__ import annotations

import multiprocessing
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import lru_cache
from typing import Any, Sequence

from ..tasks import Task, load_tasks
from .codeblock import extract_code
from .reward import RewardConfig
from .rtl_env import RTLEnv
from .types import StepResult

# ---- 工作进程里的状态 ----
_ENVS: dict[tuple, RTLEnv] = {}


@lru_cache(maxsize=1)
def _task_map() -> dict[str, Task]:
    return {t.id: t for t in load_tasks()}


def _score_one(task_id: str, code: str, with_synth: bool, cfg: RewardConfig) -> StepResult:
    key = (task_id, with_synth, repr(cfg))
    env = _ENVS.get(key)
    if env is None:
        env = _ENVS[key] = RTLEnv(_task_map()[task_id], with_synth=with_synth, reward_cfg=cfg)
    return env.step(code)


def completion_text(completion: Any) -> str:
    """字符串，或对话格式的消息列表（取最后一条 assistant 消息，content 可以是分段列表）。"""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        completion = [completion]
    if isinstance(completion, (list, tuple)):
        msgs = [m for m in completion if isinstance(m, dict) and m.get("role", "assistant") == "assistant"]
        if msgs:
            content = msgs[-1].get("content")
            if isinstance(content, list):
                return "".join(p.get("text", "") for p in content if isinstance(p, dict))
            return content or ""
        return ""
    raise TypeError(f"unsupported completion type: {type(completion).__name__}")


class RewardScorer:
    def __init__(
        self,
        workers: int | None = None,
        *,
        with_synth: bool = True,
        reward_cfg: RewardConfig | None = None,
        timeout: float = 300,
    ):
        self.workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
        self.with_synth = with_synth
        self.reward_cfg = reward_cfg or RewardConfig()
        self.timeout = timeout
        self.infra_failures = 0
        self._pool: ProcessPoolExecutor | None = None

    # ---- 进程池 ----
    def _get_pool(self) -> ProcessPoolExecutor:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"))
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def __enter__(self) -> "RewardScorer":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- 判分 ----
    def score(self, completions: Sequence[Any], task_ids: Sequence[str]) -> list[StepResult | None]:
        """每条回复的完整判分结果；基础设施出错的位置是 None。"""
        if len(completions) != len(task_ids):
            raise ValueError(f"{len(completions)} completions but {len(task_ids)} task_ids")
        known = _task_map()
        unknown = sorted({t for t in task_ids if t not in known})
        if unknown:
            raise KeyError(f"unknown (or known-broken) task ids: {unknown[:5]}")
        jobs = [(tid, extract_code(completion_text(c), known[tid].top)) for c, tid in zip(completions, task_ids)]
        for attempt in (1, 2):
            try:
                pool = self._get_pool()
                futs = [pool.submit(_score_one, tid, code, self.with_synth, self.reward_cfg) for tid, code in jobs]
                out: list[StepResult | None] = []
                for f in futs:
                    try:
                        out.append(f.result(timeout=self.timeout))
                    except BrokenProcessPool:
                        raise
                    except Exception as e:  # 超时或判分内部异常：这一条记为基础设施失败
                        self.infra_failures += 1
                        warnings.warn(f"reward scoring failed: {type(e).__name__}: {e}")
                        out.append(None)
                return out
            except BrokenProcessPool:
                self.close()  # 工作进程被杀（OOM 等）：重建进程池，整批重试一次
                if attempt == 2:
                    self.infra_failures += len(jobs)
                    warnings.warn("reward process pool broke twice; returning 0.0 for this batch")
                    return [None] * len(jobs)
        raise AssertionError("unreachable")

    def __call__(self, completions: Sequence[Any], task_id: Sequence[str] | None = None, **kwargs: Any) -> list[float]:
        if task_id is None:
            raise KeyError("reward_fn needs a `task_id` column in the dataset (TRL passes dataset columns as kwargs)")
        return [0.0 if r is None else r.reward for r in self.score(completions, task_id)]


_default: RewardScorer | None = None


def reward_fn(completions: Sequence[Any], task_id: Sequence[str] | None = None, **kwargs: Any) -> list[float]:
    """默认配置（含综合 PPA 项）的奖励函数，可以直接传给 GRPOTrainer。需要别的配置就自己建 RewardScorer。"""
    global _default
    if _default is None:
        _default = RewardScorer()
    return _default(completions, task_id, **kwargs)
