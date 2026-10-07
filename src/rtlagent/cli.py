"""命令行入口。

  rtlagent doctor                      检查工具链 / 数据集 / API key
  rtlagent solve Prob030               用 agent 解一道题
  rtlagent eval --mode single --limit 20
  rtlagent eval --mode agent --tasks Prob001 Prob030 -n 3
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .agent import Agent, AgentConfig
from .context import ContextConfig, ContextManager
from .env import RTLEnv, missing_tools
from .env.toolchain import OPTIONAL_TOOLS
from .evaluate import EvalConfig, evaluate, regrade
from .llm import LLMClient, LLMConfig
from .memory import FileMemory
from .session import Recorder
from .tasks import load_tasks
from .tasks.verilog_eval import DEFAULT_ROOT

RUNS_DIR = Path("runs")


_ENV_SOURCE: dict[str, str] = {}


def _load_dotenv() -> None:
    """读取 .env。已在 shell 中 export 的变量优先（与 python-dotenv 一致），doctor 会显示来源。"""
    env = Path(".env")
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):]
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]  # 去掉引号：DASHSCOPE_API_KEY="sk-xxx"
            if k in os.environ:
                _ENV_SOURCE[k] = "shell (overrides .env)"
            else:
                os.environ[k] = v
                _ENV_SOURCE[k] = ".env"


def _mask(key: str) -> str:
    return f"{key[:5]}...{key[-4:]} (len {len(key)})" if len(key) > 12 else f"(len {len(key)})"


def _llm_cfg(args) -> LLMConfig:
    cfg = LLMConfig()
    if args.model:
        cfg.model = args.model
    if args.base_url:
        cfg.base_url = args.base_url
    if args.temperature is not None:
        cfg.temperature = args.temperature
    return cfg


def cmd_doctor(args) -> int:
    ok = True
    miss = missing_tools()
    print(f"EDA tools: {'OK' if not miss else 'MISSING ' + str(miss)}")
    opt = [t for t in OPTIONAL_TOOLS if shutil.which(t) is None]
    if opt:
        print(f"  optional (not installed, fallback in use): {opt}")
    ok &= not miss
    has_data = DEFAULT_ROOT.exists()
    print(f"VerilogEval: {'OK (' + str(len(load_tasks())) + ' tasks)' if has_data else 'missing -> scripts/fetch_verilog_eval.sh'}")
    ok &= has_data
    cfg = LLMConfig()
    key = os.environ.get(cfg.api_key_env, "")
    src = _ENV_SOURCE.get(cfg.api_key_env, "shell")
    print(f"LLM: model={cfg.model} base_url={cfg.base_url}")
    if not key:
        hint = "" if Path(".env").exists() else " -- no .env in current directory (run from the project root)"
        print(f"  api_key: NOT SET ({cfg.api_key_env}){hint}")
        return 1
    print(f"  api_key: {_mask(key)} from {src}")
    if key != key.strip() or any(c in key for c in "\"' "):
        print("  WARNING: key contains quotes or spaces")
    # 发一个极小的请求，确认 key / base_url / 模型名都可用
    try:
        r = LLMClient(LLMConfig(max_tokens=8, max_retries=0)).chat([{"role": "user", "content": "ping"}])
        print(f"  ping: OK ({r.prompt_tokens}+{r.completion_tokens} tokens)")
    except Exception as e:
        print(f"  ping: FAILED {type(e).__name__}: {str(e)[:300]}")
        if "401" in str(e) or "api_key" in str(e).lower():
            print("  hint: check the key; international (Singapore) accounts need "
                  "RTLAGENT_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
        elif "Connection" in type(e).__name__ or "Timeout" in type(e).__name__:
            print("  hint: network/proxy problem; for a local SOCKS/HTTP proxy try NO_PROXY=dashscope.aliyuncs.com")
        elif "model" in str(e).lower():
            print("  hint: model name may be unavailable for your account; set RTLAGENT_MODEL")
        ok = False
    return 0 if ok else 1


def cmd_solve(args) -> int:
    tasks = load_tasks(ids=[args.task])
    if not tasks:
        print(f"task not found: {args.task}", file=sys.stderr)
        return 1
    task = tasks[0]
    run_dir = RUNS_DIR / f"solve_{task.id}_{time.strftime('%Y%m%d_%H%M%S')}"
    llm = LLMClient(_llm_cfg(args))
    agent = Agent(llm, context=ContextManager(ContextConfig()), cfg=AgentConfig(max_turns=args.max_turns))
    rec = Recorder(run_dir / "trajectory.jsonl")
    res = agent.run(task, run_dir / "workspace", env=RTLEnv(task), recorder=rec)
    rec.close()
    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False, default=str))
    print(f"\nrun dir: {run_dir}")
    return 0


def _failed_task_ids(run_name: str) -> list[str]:
    """从之前的一次运行里挑出没有通过（任一样本 functional_pass 为假）的题目。"""
    path = RUNS_DIR / run_name / "results.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    return sorted({r["task_id"] for r in rows if not r.get("functional_pass")})


def _passed_task_ids(run_name: str) -> list[str]:
    """之前运行里所有样本都通过的题目（用来检查 agent 会不会把对的改错）。"""
    path = RUNS_DIR / run_name / "results.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    return sorted({r["task_id"] for r in rows} - set(_failed_task_ids(run_name)))


def _select_ids(args) -> list[str] | None:
    """--tasks / --failed-from / --passed-from 组合选题；--n-failed/--n-passed 按 --seed 随机抽样（不取前 N 个，
    前 N 个偏向编号小、通常更简单的题）。--exclude 的前缀先剔除（例如调参用过的题）。"""
    if not (args.failed_from or args.passed_from):
        return args.tasks

    def pick(ids: list[str], k: int | None, tag: str) -> list[str]:
        ids = [i for i in ids if not any(i.startswith(x) for x in args.exclude or [])]
        chosen = sorted(random.Random(f"{args.seed}:{tag}").sample(ids, k)) if k is not None and k < len(ids) else ids
        print(f"{len(chosen)}/{len(ids)} {tag} tasks: {' '.join(chosen)}")
        return chosen

    ids: list[str] = []
    if args.failed_from:
        ids += pick(_failed_task_ids(args.failed_from), args.n_failed, f"failed in {args.failed_from}")
    if args.passed_from:
        ids += pick(_passed_task_ids(args.passed_from), args.n_passed, f"passed in {args.passed_from}")
    return ids


def cmd_eval(args) -> int:
    ids = _select_ids(args)
    if ids is not None and not ids:
        return 0
    tasks = load_tasks(ids=ids, limit=args.limit)
    name = args.name or f"{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}"
    out = RUNS_DIR / name
    cfg = EvalConfig(
        mode=args.mode,
        samples=args.n,
        workers=args.j,
        with_synth=not args.no_synth,
        agent=AgentConfig(max_turns=args.max_turns, spec_turn_thinking=args.spec_thinking),
        context=ContextConfig(elide_old_tool_outputs=not args.no_elide, fold_superseded_writes=not args.no_fold),
    )
    llm_cfg = _llm_cfg(args)
    out.mkdir(parents=True, exist_ok=True)
    commit = _git_commit()
    if args.resume and (out / "config.json").exists():
        # 续跑必须和原运行同一口径（HANDOFF 规则 3）：模型、参数、代码版本有一个不同就提醒
        prev = json.loads((out / "config.json").read_text())
        if prev.get("model") != llm_cfg.model:
            print(f"warning: resuming a run made with model={prev.get('model')} using model={llm_cfg.model}")
        if _run_args(prev.get("argv", [])) != _run_args(sys.argv[1:]):
            print(f"warning: resuming with different arguments than the original run: {prev.get('argv')}")
        if prev.get("git_commit") != commit:
            print(f"warning: resuming a run made at commit {prev.get('git_commit')} with code at {commit}")
    else:
        (out / "config.json").write_text(
            json.dumps({"argv": sys.argv[1:], "git_commit": commit, "model": llm_cfg.model, "base_url": llm_cfg.base_url,
                        "temperature": llm_cfg.temperature, "max_tokens": llm_cfg.max_tokens,
                        "extra_body": llm_cfg.extra_body, "tasks": [t.id for t in tasks],
                        "memory": FileMemory(args.memory).items() if args.memory else None}, indent=2)
        )
    make_memory = (lambda: FileMemory(args.memory, frozen=True)) if args.memory else None
    summary = evaluate(lambda: LLMClient(llm_cfg), tasks, out, cfg, make_memory=make_memory, resume=args.resume)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nresults: {out}")
    return 0


def _git_commit() -> str | None:
    """记录代码版本：实验可复现靠提交编号，不靠在代码里保留旧版本的开关。"""
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    return r.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def _run_args(argv: list[str]) -> list[str]:
    """比较两次运行的参数时忽略 --resume 和并发数 -j。"""
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a == "-j":
            skip = True
        elif a != "--resume" and not a.startswith("-j"):
            out.append(a)
    return out


def cmd_regrade(args) -> int:
    out = RUNS_DIR / args.run
    if not (out / "results.jsonl").exists():
        raise FileNotFoundError(f"{out / 'results.jsonl'} not found")
    summary, changes = regrade(out, with_synth=not args.no_synth, workers=args.j)
    for tag, old, new in changes:
        print(f"  {tag}: {old} -> {new}")
    print(f"{len(changes)} samples changed (backup: {out / 'results.before_regrade.jsonl'})")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    p = argparse.ArgumentParser(prog="rtlagent")
    sub = p.add_subparsers(dest="cmd", required=True)

    def llm_args(sp):
        sp.add_argument("--model")
        sp.add_argument("--base-url")
        sp.add_argument("--temperature", type=float)
        sp.add_argument("--max-turns", type=int, default=30)

    sub.add_parser("doctor")
    sp = sub.add_parser("solve")
    sp.add_argument("task", help="task id or prefix, e.g. Prob030")
    llm_args(sp)
    sp = sub.add_parser("eval")
    sp.add_argument("--mode", choices=["agent", "single"], default="agent")
    sp.add_argument("--tasks", nargs="*", help="task ids or prefixes")
    sp.add_argument("--limit", type=int)
    sp.add_argument("--failed-from", metavar="RUN", help="only tasks that failed in runs/RUN")
    sp.add_argument("--passed-from", metavar="RUN", help="tasks that passed in runs/RUN (regression check)")
    sp.add_argument("--n-failed", type=int, help="randomly sample this many of the --failed-from tasks")
    sp.add_argument("--n-passed", type=int, help="randomly sample this many of the --passed-from tasks")
    sp.add_argument("--seed", type=int, default=0, help="seed for --n-failed/--n-passed sampling")
    sp.add_argument("--exclude", nargs="*", metavar="PREFIX", help="drop these task ids/prefixes before sampling")
    sp.add_argument("--resume", action="store_true", help="re-run only samples that hit API errors in runs/NAME")
    sp.add_argument("-n", type=int, default=1, help="samples per task (for pass@k)")
    sp.add_argument("-j", type=int, default=4, help="parallel workers")
    sp.add_argument("--name", help="run name under runs/")
    sp.add_argument("--no-synth", action="store_true")
    sp.add_argument("--spec-thinking", action="store_true",
                    help="agent only: enable thinking on turn 1 (reading the spec), keep the client setting afterwards")
    sp.add_argument("--memory", metavar="FILE", help="inject lessons from this JSON file (always frozen during eval)")
    sp.add_argument("--no-elide", action="store_true", help="ablation: disable old tool output elision")
    sp.add_argument("--no-fold", action="store_true", help="ablation: disable folding of superseded file writes")
    llm_args(sp)

    sp = sub.add_parser("regrade", help="re-score saved model outputs with the current env (no LLM calls)")
    sp.add_argument("run")
    sp.add_argument("-j", type=int, default=4)
    sp.add_argument("--no-synth", action="store_true")

    args = p.parse_args(argv)
    try:
        return {"doctor": cmd_doctor, "solve": cmd_solve, "eval": cmd_eval, "regrade": cmd_regrade}[args.cmd](args)
    except (FileNotFoundError, FileExistsError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
