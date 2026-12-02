"""把已有运行整理成后训练数据：SFT 轨迹、RL 提示集、失败样本集。全程离线，不调用模型。

输出（默认 runs/m3_export/）:
  sft.jsonl           隐藏测试通过、以 submit 结束的 agent 轨迹。一行一条 {"messages", "tools", "meta"}，
                      messages 是未经上下文折叠的完整历史（OpenAI messages 格式），tools 是当时的工具定义。
  rl_prompts.jsonl    RL 提示集 {"task_id", "prompt"}，prompt 是对话格式的 single 提示，直接给 GRPOTrainer；
                      task_id 这一列会被 TRL 原样传给 rtlagent.env.trl_reward.reward_fn。
  rl_task_stats.json  每题在 --single-runs 里的通过率（挑课程、挑"简单题"用，不放进提示集里）。
  failures.jsonl      失败样本（single 带模型的回复），按 (模式, 失败类别) 的统计写在 manifest.json 里。
  manifest.json       本次导出的参数、各集合大小、被丢弃的原因、泄漏检查结果。

隐藏判分信息不能进入任何训练数据：
- 只读轨迹里的 "message" 事件，不读 "tool" / "end" 事件（里面有 submit 的完整判分结果 data）。
- submit 之后那条 tool 消息（"submitted. hidden evaluation: ..., reward=..."）整条换成 "submitted."。
- 绝对路径（暴露本机目录和运行名）改成工作区相对路径。
- 导出前逐条检查：判分字段名、"hidden evaluation"、"reward="、本机路径、以及参考实现 / 隐藏 testbench 里
  足够长的整行文本，只要出现在一条轨迹里就丢弃这条轨迹并记入 manifest。

用法示例:
  uv run python scripts/export_traj.py --runs agent_v4_p0 agent_v4_heldout \\
      --exclude-tasks-from main_single_nothink --exclude-tasks Prob045 ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rtlagent.agent import prompts
from rtlagent.env.codeblock import extract_code
from rtlagent.tasks import Task, load_tasks
from rtlagent.tools import default_registry

# M0（devlog #21）找出的"判分本身有问题"的题：做 RL 提示集时默认排除，--include-flagged 可以放回来。
# 这是 testbench 层面的元信息，只写在 manifest 里，不会进到给模型看的任何地方。
FLAGGED_TASKS = {
    "Prob053": "weak stimulus: only 1/100 samples is checked",
    "Prob095": "no reset at power-up: one segment is not checked",
    "Prob136": "no reset at power-up: one segment is not checked",
    "Prob034": "spec gives no initial value: a correct design that sets none is judged wrong",
    "Prob104": "spec gives no initial value: a correct design that sets none is judged wrong",
}

# 出现在训练数据里就算泄漏的子串（判分结果的字段名和 submit 的回执文字）
FORBIDDEN_SUBSTRINGS = (
    "hidden evaluation",
    "reward=",
    "functional_pass",
    "output_hints",
    "ref_ppa",
    "cell_breakdown",
    "/workspaces/",
    "/Users/",
)
_WORKSPACE_PATH_RE = re.compile(r"(?:/[\w.\-]+)+/workspaces/[^/\s]+__s\d+/")
SUBMIT_ACK = "submitted."
MIN_LEAK_LINE = 40  # 参考实现 / testbench 的整行文本至少这么长才拿来比对，太短的行（end、endmodule）到处都有


def _norm(line: str) -> str:
    return " ".join(line.split())


def task_prefix(task_id: str) -> str:
    return task_id.split("_", 1)[0]


# ---------------- 读取 ----------------
def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_results(runs_dir: Path, run: str) -> list[dict]:
    p = runs_dir / run / "results.jsonl"
    if not p.is_file():
        raise SystemExit(f"{p} not found")
    return read_jsonl(p)


def traj_path(runs_dir: Path, run: str, row: dict) -> Path:
    return runs_dir / run / "trajectories" / f"{row['task_id']}__s{row['sample']}.jsonl"


# ---------------- 清洗 ----------------
def sanitize_messages(messages: list[dict]) -> list[dict]:
    """去掉判分回执和本机路径。返回新列表，不改原消息。"""
    submit_ids = {
        c["id"]
        for m in messages
        if m.get("role") == "assistant"
        for c in m.get("tool_calls") or []
        if c["function"]["name"] == "submit"
    }
    out = []
    for m in messages:
        m = json.loads(json.dumps(m))  # 深拷贝
        if m.get("role") == "tool" and m.get("tool_call_id") in submit_ids:
            m["content"] = SUBMIT_ACK
        elif isinstance(m.get("content"), str):
            m["content"] = _WORKSPACE_PATH_RE.sub("", m["content"])
        out.append(m)
    return out


def message_text(messages: list[dict]) -> str:
    """消息里所有文字（内容 + 工具调用参数），用来做泄漏检查。"""
    parts = []
    for m in messages:
        parts.append(m.get("content") or "")
        for c in m.get("tool_calls") or []:
            parts.append(c["function"]["arguments"])
    return "\n".join(parts)


def hidden_lines(task: Task) -> set[str]:
    """参考实现和隐藏 testbench 里的长整行（去掉规格里本来就有的行）。"""
    spec = {_norm(ln) for ln in task.spec.splitlines()}
    lines = set()
    for p in (task.ref_path, task.test_path):
        for ln in p.read_text().splitlines():
            n = _norm(ln)
            if len(n) >= MIN_LEAK_LINE and n not in spec:
                lines.add(n)
    return lines


def find_leaks(messages: list[dict], hidden: set[str]) -> list[str]:
    text = message_text(messages)
    leaks = [f"substring {s!r}" for s in FORBIDDEN_SUBSTRINGS if s in text]
    seen = {_norm(ln) for ln in text.splitlines()}
    # agent 自己的 testbench 里的行和隐藏文件逐字相同的概率很小；有就按泄漏处理，宁可多丢
    leaks += [f"hidden line {ln[:60]!r}" for ln in sorted(hidden & seen)[:3]]
    return leaks


# ---------------- 导出 ----------------
def export(args: argparse.Namespace) -> dict:
    runs_dir = Path(args.runs_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = {t.id: t for t in load_tasks()}

    excluded = set(args.exclude_tasks or [])
    for run in args.exclude_tasks_from or []:
        excluded |= {r["task_id"] for r in load_results(runs_dir, run)}
    is_excluded = lambda tid: tid in excluded or task_prefix(tid) in excluded  # noqa: E731  支持 Prob045 这种前缀

    manifest: dict = {"args": vars(args), "excluded_task_count": len(excluded)}
    tool_names = default_registry().names()
    hidden_cache: dict[str, set[str]] = {}

    # ---- SFT ----
    drops: Counter = Counter()
    cands: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for run in args.runs:
        for row in load_results(runs_dir, run):
            tid = row["task_id"]
            if row.get("mode") != "agent":
                drops["not an agent run"] += 1
            elif not row.get("functional_pass") or row.get("failure") != "none":
                drops["hidden test not passed"] += 1
            elif row.get("stop_reason") != "submitted":
                drops["did not end with submit"] += 1  # 自动提交的轨迹里模型没有调用 submit，学了会学成不提交
            elif is_excluded(tid):
                drops["excluded task"] += 1
            elif tid not in tasks:
                drops["unknown task"] += 1
            else:
                cands[tid].append((row.get("prompt_tokens") or 0, {**row, "run": run}))
    sft, prompt_versions = [], Counter()
    for tid in sorted(cands):
        picked = 0
        for _, row in sorted(cands[tid], key=lambda x: x[0]):
            if picked >= args.max_per_task:
                drops["over --max-per-task"] += 1
                continue
            tp = traj_path(runs_dir, row["run"], row)
            if not tp.is_file():
                drops["trajectory file missing"] += 1
                continue
            events = read_jsonl(tp)
            start = next((e for e in events if e["event"] == "start"), {})
            if start.get("tools") != tool_names:
                drops["different tool set"] += 1
                continue
            messages = sanitize_messages([e["message"] for e in events if e["event"] == "message"])
            hidden = hidden_cache.setdefault(tid, hidden_lines(tasks[tid]))
            leaks = find_leaks(messages, hidden)
            if leaks:
                drops["leak check failed"] += 1
                manifest.setdefault("leak_drops", []).append({"run": row["run"], "task_id": tid, "sample": row["sample"], "why": leaks})
                continue
            sys_hash = hashlib.sha1(messages[0]["content"].encode()).hexdigest()[:8]
            prompt_versions[sys_hash] += 1
            sft.append(
                {
                    "messages": messages,
                    "tools": default_registry().schemas(),
                    "meta": {"task_id": tid, "run": row["run"], "sample": row["sample"], "turns": row.get("turns"), "system_prompt": sys_hash},
                }
            )
            picked += 1
    (out / "sft.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sft))
    manifest["sft"] = {"trajectories": len(sft), "tasks": len({r["meta"]["task_id"] for r in sft}), "dropped": dict(drops), "system_prompt_versions": dict(prompt_versions)}

    # ---- RL 提示集 ----
    flagged = {tid: FLAGGED_TASKS[task_prefix(tid)] for tid in tasks if task_prefix(tid) in FLAGGED_TASKS}
    rl, skipped = [], Counter()
    for tid, t in sorted(tasks.items()):
        if is_excluded(tid):
            skipped["excluded task"] += 1
        elif tid in flagged and not args.include_flagged:
            skipped["flagged by M0"] += 1
        else:
            rl.append({"task_id": tid, "prompt": [{"role": "user", "content": prompts.SINGLE_SHOT_PROMPT.format(spec=t.spec.strip())}]})
    (out / "rl_prompts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rl))
    manifest["rl_prompts"] = {"tasks": len(rl), "skipped": dict(skipped), "flagged_by_m0": flagged}

    # ---- 每题通过率（single 运行） ----
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for run in args.single_runs:
        if not (runs_dir / run / "results.jsonl").is_file():
            manifest.setdefault("missing_single_runs", []).append(run)
            continue
        for row in load_results(runs_dir, run):
            if row.get("stop_reason") in ("error", "aborted") or is_excluded(row["task_id"]):
                continue  # 调用失败不算通过也不算失败（devlog #9）；评测集的题不放进给训练用的统计
            stats[row["task_id"]][0] += int(bool(row.get("functional_pass")))
            stats[row["task_id"]][1] += 1
    (out / "rl_task_stats.json").write_text(
        json.dumps({tid: {"passed": p, "samples": n, "pass_rate": round(p / n, 3)} for tid, (p, n) in sorted(stats.items())}, indent=1)
    )

    # ---- 失败样本集 ----
    failures, by_cat = [], Counter()
    for run in list(args.runs) + list(args.single_runs):
        if not (runs_dir / run / "results.jsonl").is_file():
            continue
        for row in load_results(runs_dir, run):
            if row.get("functional_pass") or is_excluded(row["task_id"]):
                continue
            infra = row.get("stop_reason") in ("error", "aborted")
            cat = "infra_error" if infra else row.get("failure", "no_result")
            rec = {"run": run, "task_id": row["task_id"], "sample": row["sample"], "mode": row.get("mode"), "stop_reason": row.get("stop_reason"), "failure": cat}
            if row.get("mode") == "single" and not infra:
                tp = traj_path(runs_dir, run, row)
                if tp.is_file():
                    replies = [e["message"] for e in read_jsonl(tp) if e["event"] == "message" and e["message"]["role"] == "assistant"]
                    if replies:
                        rec["completion"] = replies[-1].get("content") or ""
            failures.append(rec)
            by_cat[(row.get("mode"), cat)] += 1
    (out / "failures.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in failures))
    manifest["failures"] = {"total": len(failures), "by_mode_and_category": {f"{m}/{c}": n for (m, c), n in sorted(by_cat.items(), key=lambda kv: -kv[1])}}

    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False, default=str))
    return manifest


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="agent 运行名（runs/ 下的目录）。明确列出，不做默认，避免混进旧版 prompt 的轨迹")
    p.add_argument("--single-runs", nargs="*", default=["single_nothink"], help="single 运行名：用于每题通过率和 single 失败样本")
    p.add_argument("--exclude-tasks", nargs="*", help="排除的题号或前缀（评测集 / 开发集），SFT、RL、失败集都会排除")
    p.add_argument("--exclude-tasks-from", nargs="*", help="排除这些运行里出现过的所有题")
    p.add_argument("--max-per-task", type=int, default=2, help="每题最多取几条 SFT 轨迹（取 prompt token 最少的）")
    p.add_argument("--include-flagged", action="store_true", help="RL 提示集里保留 M0 标注的有问题的题")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", default="runs/m3_export")
    a = p.parse_args(argv)
    m = export(a)
    print(f"sft: {m['sft']['trajectories']} trajectories / {m['sft']['tasks']} tasks, dropped {m['sft']['dropped']}")
    print(f"     system prompt versions: {m['sft']['system_prompt_versions']}")
    print(f"rl prompts: {m['rl_prompts']['tasks']} tasks, skipped {m['rl_prompts']['skipped']}")
    print(f"failures: {m['failures']['total']}")
    for k, n in m["failures"]["by_mode_and_category"].items():
        print(f"  {k:28s} {n}")
    if m.get("leak_drops"):
        print(f"WARNING: {len(m['leak_drops'])} trajectories dropped by the leak check, see manifest.json", file=sys.stderr)
    print(f"wrote {a.out}/")
    return m


if __name__ == "__main__":
    main()
