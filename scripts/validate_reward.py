"""验证 RL 奖励函数（rtlagent.env.trl_reward）和判分环境一致，并测它的吞吐。离线，0 token。

四项检查:
  1. 真实回复：把已有 single 运行里模型的回复、agent 运行里最终提交的代码交给奖励函数，结果要和运行记录里的判分（regrade 之后）逐条一致。
  2. M0 变异体：每个变异体包成 ```verilog 代码块交给奖励函数，要和直接调 RTLEnv.step 的 reward / 失败类别一致。
  3. 组内方差：同一题的多个样本里，reward 不全相同的比例（GRPO 的优势要靠组内差异；全相同的组梯度为 0）。
  4. 吞吐：一组 8 个样本判分要多少秒（冷启动 / 热启动，全部正确的最坏情况 / 混合）。

用法: uv run python scripts/validate_reward.py [--runs-dir ...] [-j 8]
结果写到 runs/m3_reward_validation/report.json。1 或 2 有任何不一致时退出码为 1。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 复用 mutation_test.py 里的变异体生成

import mutation_test as mt  # noqa: E402

from rtlagent.env import RTLEnv, interface  # noqa: E402
from rtlagent.env.trl_reward import RewardScorer  # noqa: E402
from rtlagent.tasks import load_tasks  # noqa: E402

REWARD_TOL = 1e-6


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def fenced(code: str) -> str:
    return f"Here is the design:\n```verilog\n{code}\n```\n"


def last_reply(runs_dir: Path, run: str, row: dict) -> str | None:
    p = runs_dir / run / "trajectories" / f"{row['task_id']}__s{row['sample']}.jsonl"
    if not p.is_file():
        return None
    replies = [e["message"] for e in read_jsonl(p) if e["event"] == "message" and e["message"]["role"] == "assistant"]
    return (replies[-1].get("content") or "") if replies else None


def build_mutants(task) -> list[tuple[str, str, str, dict]]:
    """(task_id, 变异体名, 代码, 直接 RTLEnv.step 的判分)，包括参考实现本身。变异体和 mutation_test.run_task 同一口径。"""
    d = Path(tempfile.mkdtemp(prefix=f"valmut_{task.id}_"))
    src = d / "ref.sv"
    src.write_text(task.ref_path.read_text().replace(task.ref_top, task.top))
    ports = interface.extract_ports(src, task.top)
    if not ports:
        return []
    samples, end = mt.ref_run_info(task)
    env = RTLEnv(task)
    codes = [("ref", src.read_text())] + list(mt.mutants(task, ports, samples, end).items())
    out = []
    for n, c in codes:
        r = env.step(c)
        out.append((task.id, n, c, {"failure": r.failure.value, "reward": r.reward}))
    return out


def compare(scorer: RewardScorer, items: list[tuple[str, str, str]], expected: dict[tuple[str, str], dict]) -> dict:
    """items: (task_id, label, 回复文字)。expected: (task_id, label) -> {failure, reward}。"""
    results = scorer.score([t for _, _, t in items], [i for i, _, _ in items])
    bad, infra = [], 0
    for (tid, label, _), r in zip(items, results):
        exp = expected[(tid, label)]
        if r is None:
            infra += 1
            bad.append({"task": tid, "item": label, "why": "infra failure"})
        elif r.failure.value != exp["failure"] or abs(r.reward - exp["reward"]) > REWARD_TOL:
            bad.append({"task": tid, "item": label, "stored": [exp["failure"], exp["reward"]], "now": [r.failure.value, round(r.reward, 6)]})
    return {"checked": len(items), "agree": len(items) - len(bad), "infra_failures": infra, "disagreements": bad}


def check_real(scorer: RewardScorer, runs_dir: Path, runs: list[str]) -> dict:
    per_run = {}
    for run in runs:
        rp = runs_dir / run / "results.jsonl"
        if not rp.is_file():
            per_run[run] = {"skipped": "no results.jsonl"}
            continue
        items, expected = [], {}
        for row in read_jsonl(rp):
            if row.get("stop_reason") in ("error", "aborted") or "task_id" not in row:
                continue
            if row.get("mode") == "single":
                text = last_reply(runs_dir, run, row)
            else:  # agent：运行结束时记录了真正被判分的代码（旧运行没有这个文件，跳过）
                sub = runs_dir / run / "workspaces" / f"{row['task_id']}__s{row['sample']}" / "submitted.sv"
                text = fenced(sub.read_text()) if sub.is_file() else None
            if text is None:
                continue
            label = f"s{row['sample']}"
            items.append((row["task_id"], label, text))
            expected[(row["task_id"], label)] = {"failure": row["failure"], "reward": row["reward"]}
        per_run[run] = compare(scorer, items, expected) if items else {"skipped": "no gradable samples"}
    return per_run


def check_mutants(scorer: RewardScorer, tasks: list, workers: int) -> tuple[dict, dict[str, list[tuple[str, str, str]]]]:
    """期望值直接由 RTLEnv.step 算出（不依赖 runs/mutation_test 的记录，那个文件常被小规模运行覆盖）。"""
    with ProcessPoolExecutor(workers) as ex:
        built = [m for ms in ex.map(build_mutants, tasks) for m in ms]
    by_task: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    items, expected = [], {}
    for tid, name, code, exp in built:
        by_task[tid].append((tid, name, code))
        items.append((tid, name, fenced(code)))
        expected[(tid, name)] = exp
    return compare(scorer, items, expected), by_task


def group_variance(runs_dir: Path, runs: list[str], same_config: str | None) -> dict:
    def stats(rows: list[dict]) -> dict:
        by_task: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_task[r["task_id"]].append(r)
        groups = {t: rs for t, rs in by_task.items() if len(rs) >= 2}
        reward_var = [t for t, rs in groups.items() if max(r["reward"] for r in rs) - min(r["reward"] for r in rs) > 1e-9]
        outcome_var = [t for t, rs in groups.items() if len({bool(r["functional_pass"]) for r in rs}) > 1]
        sizes = Counter(len(rs) for rs in groups.values())
        n = len(groups)
        return {
            "tasks_with_2plus_samples": n,
            "group_sizes": dict(sorted(sizes.items())),
            "reward_differs_in_group": f"{len(reward_var)}/{n}" if n else "0/0",
            "pass_and_fail_in_group": f"{len(outcome_var)}/{n}" if n else "0/0",
            "reward_differs_frac": round(len(reward_var) / n, 3) if n else None,
            "pass_and_fail_frac": round(len(outcome_var) / n, 3) if n else None,
        }

    def load(run: str) -> list[dict]:
        p = runs_dir / run / "results.jsonl"
        if not p.is_file():
            return []
        return [r for r in read_jsonl(p) if r.get("mode") == "single" and r.get("stop_reason") not in ("error", "aborted") and "task_id" in r]

    out = {"pooled_across_runs": stats([r for run in runs for r in load(run)])}
    if same_config:
        out[f"same_config:{same_config}"] = stats(load(same_config))
    return out


def timing(by_task: dict[str, list[tuple[str, str, str]]], workers_list: list[int], n_tasks: int) -> dict:
    ids = sorted(by_task)
    pick = ids[:: max(1, len(ids) // n_tasks)][:n_tasks]
    out = {}
    for w in workers_list:
        res = {"all_correct_first_call": [], "all_correct_warm": [], "mixed_warm": []}
        with RewardScorer(workers=w) as s:
            s.score([fenced(by_task[pick[0]][0][2])] * w, [pick[0]] * w)  # 先把进程拉起来；每题的参考端口 / PPA 缓存仍是冷的
            for tid in pick:
                ref = fenced(by_task[tid][0][2])
                mixed = [ref] + [fenced(c) for _, _, c in by_task[tid][1:8]]
                mixed += [ref] * (8 - len(mixed))
                # 全部正确是最坏情况（每条都要跑完仿真和综合）；第一次调用时各 worker 还没缓存这一题的参考实现
                for key, group in (("all_correct_first_call", [ref] * 8), ("all_correct_warm", [ref] * 8), ("mixed_warm", mixed)):
                    t0 = time.perf_counter()
                    s.score(group, [tid] * 8)
                    res[key].append(time.perf_counter() - t0)
        q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]  # noqa: E731
        out[f"workers={w}"] = {k: {"p50": round(statistics.median(v), 2), "p95": round(q(v, 0.95), 2), "n": len(v)} for k, v in res.items()}
    return {"tasks_timed": len(pick), "seconds_per_group_of_8": out}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--single-runs", nargs="+", default=["single_nothink", "single_full", "single_baseline", "main_single_nothink", "main_single_full"])
    p.add_argument("--agent-runs", nargs="*", default=["main_agent_v4", "m2b_agent_spec_think", "m2b_agent_spec_think_b"], help="agent 运行：用 submitted.sv 检查奖励函数和运行记录里的判分一致")
    p.add_argument("--same-config-run", default="main_single_nothink", help="用来看组内方差的、同一配置多样本的运行")
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--time-tasks", type=int, default=12)
    p.add_argument("-j", type=int, default=8)
    p.add_argument("--out", default="runs/m3_reward_validation")
    a = p.parse_args()
    runs_dir = Path(a.runs_dir)
    tasks = load_tasks(ids=a.tasks) if a.tasks else load_tasks()

    report: dict = {}
    with RewardScorer(workers=a.j) as scorer:
        print("1/4 real single-run completions ...", flush=True)
        report["real_completions"] = check_real(scorer, runs_dir, a.single_runs + a.agent_runs)
        print("2/4 M0 mutants ...", flush=True)
        report["m0_mutants"], by_task = check_mutants(scorer, tasks, a.j)
    print("3/4 group variance ...", flush=True)
    report["group_variance"] = group_variance(runs_dir, a.single_runs, a.same_config_run)
    print("4/4 throughput ...", flush=True)
    report["timing"] = timing(by_task, [4, a.j] if a.j != 4 else [4], a.time_tasks)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))

    bad = 0
    print("\n== real completions: reward_fn vs stored grading")
    for run, r in report["real_completions"].items():
        if "skipped" in r:
            print(f"  {run}: skipped ({r['skipped']})")
            continue
        print(f"  {run}: {r['agree']}/{r['checked']} agree, infra failures {r['infra_failures']}")
        bad += len(r["disagreements"])
        for d in r["disagreements"][:10]:
            print(f"    {d}")
    m = report["m0_mutants"]
    print(f"== M0 mutants: {m['agree']}/{m['checked']} agree with a direct RTLEnv.step, infra failures {m['infra_failures']}")
    bad += len(m["disagreements"])
    for d in m["disagreements"][:10]:
        print(f"    {d}")
    print("== group variance")
    for k, v in report["group_variance"].items():
        print(f"  {k}: {v}")
    print("== seconds per group of 8")
    print(f"  {report['timing']['tasks_timed']} tasks timed")
    for w, v in report["timing"]["seconds_per_group_of_8"].items():
        print(f"  {w}: " + "; ".join(f"{k} p50={x['p50']} p95={x['p95']}" for k, x in v.items()))
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
