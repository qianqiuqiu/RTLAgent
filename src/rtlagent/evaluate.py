"""评测：单次生成 (single) vs agent，统计 pass@k、失败分布、token 与轮数。"""

from __future__ import annotations

import json
import re
import shutil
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
from .memory import Memory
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


# 这些停止原因属于基础设施问题（API 调用失败），不是模型能力问题
INFRA_STOP_REASONS = ("error", "aborted")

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


def run_single(llm: ChatModel, task: Task, env: RTLEnv, rec: Recorder, memory: Memory | None = None) -> dict:
    lessons = memory.recall(task.spec) if memory else ""
    spec = task.spec.strip()
    if lessons:  # 没有经验时 prompt 与之前逐字相同，M1 的基线不受影响
        spec += "\n" + prompts.MEMORY_TEMPLATE.format(lessons=lessons).rstrip()
    messages = [{"role": "user", "content": prompts.SINGLE_SHOT_PROMPT.format(spec=spec)}]
    resp = llm.chat(messages)
    code = extract_code(resp.content or "", task.top)
    res = env.step(code)
    rec.log("message", message=messages[0])
    rec.log("llm", finish_reason=resp.finish_reason, reasoning_chars=len(resp.reasoning or ""), reasoning=resp.reasoning)
    rec.log("message", message=resp.to_message())
    rec.log("end", result=res.to_dict())
    return {
        "turns": 1,
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "finish_reason": resp.finish_reason,          # "length" 表示输出被截断
        "reasoning_chars": len(resp.reasoning or ""),
        "stop_reason": "single",
        "result": res.to_dict(),
    }


def evaluate(
    make_llm: Callable[[], ChatModel],
    tasks: list[Task],
    out_dir: Path,
    cfg: EvalConfig,
    make_memory: Callable[[], object] | None = None,
    resume: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    kept: list[dict] = []
    if results_path.exists():
        if not resume:
            raise FileExistsError(f"{results_path} already exists; use another --name, --resume, or delete {out_dir}")
        # 续跑：保留正常完成的样本，只重跑调用失败 / 被中止的样本
        old = [json.loads(ln) for ln in results_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        kept = [r for r in old if r.get("stop_reason") not in INFRA_STOP_REASONS]
        results_path.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in kept))
        print(f"resume: keeping {len(kept)} finished samples, re-running {len(old) - len(kept)}")
    done = {(r["task_id"], r["sample"]) for r in kept}
    lock = threading.Lock()
    abort = threading.Event()  # 鉴权/配置类错误不会自愈，第一次出现就停掉后续任务，避免空跑
    llm = make_llm()  # 客户端线程安全，共享即可

    def job(task: Task, sample: int) -> dict:
        tag = f"{task.id}__s{sample}"
        if abort.is_set():
            return {"task_id": task.id, "sample": sample, "mode": cfg.mode, "stop_reason": "aborted",
                    "failure": "no_result", "functional_pass": False, "reward": 0.0}
        env = RTLEnv(task, with_synth=cfg.with_synth)
        traj = out_dir / "trajectories" / f"{tag}.jsonl"
        traj.unlink(missing_ok=True)  # 续跑时丢弃失败那次的轨迹
        shutil.rmtree(out_dir / "workspaces" / tag, ignore_errors=True)
        rec = Recorder(traj)
        try:
            if cfg.mode == "single":
                row = run_single(llm, task, env, rec, memory=make_memory() if make_memory else None)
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

    jobs = [(t, s) for t in tasks for s in range(cfg.samples) if (t.id, s) not in done]
    with ThreadPoolExecutor(cfg.workers) as ex:
        rows = kept + list(ex.map(lambda a: job(*a), jobs))
    summary = summarize(rows, cfg.samples)
    if kept:
        summary["resumed_from_samples"] = len(kept)  # usage 只统计本次新增调用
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
    # 排除 API 调用失败的样本后的通过率：调用失败不代表模型做错，补跑前用这个数
    valid = [r for r in rows if r.get("stop_reason") not in INFRA_STOP_REASONS]
    infra = len(rows) - len(valid)
    return {
        "tasks": len(by_task),
        "samples_per_task": n_samples,
        **pass_k,
        "infra_errors": infra,
        "pass_rate_excl_infra_errors": round(sum(r["functional_pass"] for r in valid) / len(valid), 4) if valid else 0.0,
        "mean_reward": round(sum(r["reward"] for r in rows) / n, 4),
        "failure_distribution": dict(Counter(r["failure"] for r in rows).most_common()),
        "stop_reasons": dict(Counter(r.get("stop_reason") for r in rows).most_common()),
        "mean_turns": round(sum(r.get("turns") or 0 for r in rows) / n, 2),
        "mean_prompt_tokens": round(sum(r.get("prompt_tokens") or 0 for r in rows) / n),
        "mean_completion_tokens": round(sum(r.get("completion_tokens") or 0 for r in rows) / n),
        "truncated_outputs": sum(r.get("finish_reason") == "length" for r in rows),
    }


def _submitted_code(out_dir: Path, row: dict) -> str | None:
    """从轨迹里取出当时被判分的代码：single 模式取模型回复，agent 模式取提交的文件。"""
    tag = f"{row['task_id']}__s{row['sample']}"
    traj = out_dir / "trajectories" / f"{tag}.jsonl"
    if not traj.exists():
        return None
    events = [json.loads(ln) for ln in traj.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if row.get("mode") == "single":
        replies = [e["message"] for e in events if e["event"] == "message" and e["message"]["role"] == "assistant"]
        return extract_code(replies[-1].get("content") or "") if replies else None
    submitted = out_dir / "workspaces" / tag / "submitted.sv"
    if submitted.is_file():  # 新运行：记录了真正被判分的代码
        return submitted.read_text()
    # 旧运行：取提交时的路径。auto_submitted_verified 交的是快照，这里拿到的是最新文件，可能不是同一份
    path = "TopModule.sv"
    for e in events:
        if e["event"] == "tool" and e.get("name") == "submit":
            try:
                path = json.loads(e.get("arguments") or "{}").get("path", path)
            except ValueError:
                pass
    f = out_dir / "workspaces" / tag / path
    return f.read_text() if f.is_file() else None


def regrade(out_dir: Path, with_synth: bool = True, workers: int = 4) -> tuple[dict, list[tuple[str, str, str]]]:
    """用当前的环境重新判分已有的模型输出，不调用模型。环境修 bug 后用它更新历史结果。"""
    from .tasks import load_tasks

    results_path = out_dir / "results.jsonl"
    rows = [json.loads(ln) for ln in results_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tasks = {t.id: t for t in load_tasks(ids=sorted({r["task_id"] for r in rows}))}

    def one(row: dict) -> dict:
        if row.get("stop_reason") in INFRA_STOP_REASONS or row["task_id"] not in tasks:
            return row
        code = _submitted_code(out_dir, row)
        if code is None:
            return row
        res = RTLEnv(tasks[row["task_id"]], with_synth=with_synth).step(code)
        new = dict(row, result=res.to_dict())
        new["failure"] = res.failure.value
        new["functional_pass"] = res.functional_pass
        new["reward"] = res.reward
        return new

    with ThreadPoolExecutor(workers) as ex:
        new_rows = list(ex.map(one, rows))
    changes = [
        (f"{o['task_id']}__s{o['sample']}", o["failure"], n["failure"])
        for o, n in zip(rows, new_rows)
        if o["failure"] != n["failure"]
    ]
    backup = out_dir / "results.before_regrade.jsonl"
    if not backup.exists():
        backup.write_text(results_path.read_text(encoding="utf-8"), encoding="utf-8")
    results_path.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in new_rows))
    n_samples = max((r["sample"] for r in new_rows), default=0) + 1
    summary = summarize(new_rows, n_samples)
    old_path = out_dir / "summary.json"
    if old_path.exists():  # 保留原始 token 用量
        old = json.loads(old_path.read_text())
        for k in ("usage", "cost_cny"):
            if k in old:
                summary[k] = old[k]
    summary["regraded"] = True
    old_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary, changes
