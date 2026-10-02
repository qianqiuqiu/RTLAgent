"""评测：单次生成 (single) vs agent，统计 pass@k、失败分布、token 与轮数。"""

from __future__ import annotations

import json
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from math import comb
from pathlib import Path
from typing import Callable

from .agent import Agent, AgentConfig
from .agent import prompts
from .context import ContextConfig, ContextManager
from .env import RTLEnv
from .llm.client import ChatModel
from .session import Recorder
from .tasks import Task

_CODE_RE = re.compile(r"```(?:verilog|systemverilog|sv|v)?\s*\n(.*?)```", re.S | re.I)


def extract_code(text: str, top: str = "TopModule") -> str:
    blocks = _CODE_RE.findall(text or "")
    for b in blocks:
        if f"module {top}" in b:
            return b
    if blocks:
        return blocks[0]
    return text or ""


# 配置类错误：重试或换题都不会好，出现一次就停
_FATAL_ERRORS = ("AuthenticationError", "PermissionDeniedError", "NotFoundError", "url error", "model_not_found")


def pass_at_k(n: int, c: int, k: int) -> float:
    """无偏估计 (Chen et al., 2021)。"""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


@dataclass
class EvalConfig:
    mode: str = "agent"                      # agent | single
    samples: int = 1
    workers: int = 4
    with_synth: bool = True
    agent: AgentConfig = field(default_factory=AgentConfig)
    context: ContextConfig = field(default_factory=ContextConfig)


def run_single(llm: ChatModel, task: Task, env: RTLEnv, rec: Recorder) -> dict:
    messages = [{"role": "user", "content": prompts.SINGLE_SHOT_PROMPT.format(spec=task.spec.strip())}]
    resp = llm.chat(messages)
    code = extract_code(resp.content or "", task.top)
    res = env.step(code)
    rec.log("message", message=messages[0])
    rec.log("message", message=resp.to_message())
    rec.log("end", result=res.to_dict())
    return {
        "turns": 1,
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "stop_reason": "single",
        "result": res.to_dict(),
    }


def evaluate(
    make_llm: Callable[[], ChatModel],
    tasks: list[Task],
    out_dir: Path,
    cfg: EvalConfig,
    make_memory: Callable[[], object] | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    if results_path.exists():
        raise FileExistsError(f"{results_path} already exists; use another --name or delete {out_dir}")
    lock = threading.Lock()
    abort = threading.Event()  # 鉴权/配置类错误不会自愈，第一次出现就停掉后续任务，避免空跑
    llm = make_llm()  # 客户端线程安全，共享即可

    def job(task: Task, sample: int) -> dict:
        tag = f"{task.id}__s{sample}"
        if abort.is_set():
            return {"task_id": task.id, "sample": sample, "mode": cfg.mode, "stop_reason": "aborted",
                    "failure": "no_result", "functional_pass": False, "reward": 0.0}
        env = RTLEnv(task, with_synth=cfg.with_synth)
        rec = Recorder(out_dir / "trajectories" / f"{tag}.jsonl")
        try:
            if cfg.mode == "single":
                row = run_single(llm, task, env, rec)
            else:
                agent = Agent(
                    llm,
                    context=ContextManager(cfg.context),
                    memory=make_memory() if make_memory else None,
                    cfg=cfg.agent,
                )
                row = agent.run(task, out_dir / "workspaces" / tag, env=env, recorder=rec).to_dict()
        except Exception as e:
            row = {"stop_reason": "error", "error": f"{type(e).__name__}: {e}", "result": None}
        finally:
            rec.close()
        row.update(task_id=task.id, sample=sample, mode=cfg.mode)
        res = row.get("result") or {}
        row["failure"] = res.get("failure", "no_result")
        row["functional_pass"] = bool(res.get("functional_pass"))
        row["reward"] = res.get("reward", 0.0)
        with lock:
            with open(results_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            print(f"[{row['failure']:>18}] {tag}  reward={row['reward']:.2f}  turns={row.get('turns')}", flush=True)
            if row.get("error"):
                print(f"    error: {row['error'][:300]}", flush=True)
        if any(k in (row.get("error") or "") for k in _FATAL_ERRORS) and not abort.is_set():
            abort.set()
            print("fatal API error, aborting remaining tasks (run `rtlagent doctor`)", flush=True)
        return row

    jobs = [(t, s) for t in tasks for s in range(cfg.samples)]
    with ThreadPoolExecutor(cfg.workers) as ex:
        rows = list(ex.map(lambda a: job(*a), jobs))
    summary = summarize(rows, cfg.samples)
    summary["usage"] = llm.usage.to_dict()
    cost = getattr(llm, "cfg", None) and llm.usage.cost(llm.cfg)
    if cost is not None:
        summary["cost_cny"] = round(cost, 4)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def summarize(rows: list[dict], n_samples: int) -> dict:
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)
    ks = [k for k in (1, 3, 5, 10) if k <= n_samples]
    pass_k = {}
    for k in ks:
        vals = [pass_at_k(len(rs), sum(r["functional_pass"] for r in rs), k) for rs in by_task.values()]
        pass_k[f"pass@{k}"] = round(sum(vals) / len(vals), 4) if vals else 0.0
    n = len(rows) or 1
    return {
        "tasks": len(by_task),
        "samples_per_task": n_samples,
        **pass_k,
        "mean_reward": round(sum(r["reward"] for r in rows) / n, 4),
        "failure_distribution": dict(Counter(r["failure"] for r in rows).most_common()),
        "stop_reasons": dict(Counter(r.get("stop_reason") for r in rows).most_common()),
        "mean_turns": round(sum(r.get("turns") or 0 for r in rows) / n, 2),
        "mean_prompt_tokens": round(sum(r.get("prompt_tokens") or 0 for r in rows) / n),
        "mean_completion_tokens": round(sum(r.get("completion_tokens") or 0 for r in rows) / n),
    }
