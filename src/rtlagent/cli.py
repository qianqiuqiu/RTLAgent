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
import sys
import time
from pathlib import Path

from .agent import Agent, AgentConfig
from .context import ContextConfig, ContextManager
from .env import RTLEnv, missing_tools
from .evaluate import EvalConfig, evaluate
from .llm import LLMClient, LLMConfig
from .session import Recorder
from .tasks import load_tasks
from .tasks.verilog_eval import DEFAULT_ROOT

RUNS_DIR = Path("runs")


def _load_dotenv() -> None:
    env = Path(".env")
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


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
    ok &= not miss
    has_data = DEFAULT_ROOT.exists()
    print(f"VerilogEval: {'OK (' + str(len(load_tasks())) + ' tasks)' if has_data else 'missing -> scripts/fetch_verilog_eval.sh'}")
    ok &= has_data
    cfg = LLMConfig()
    has_key = bool(os.environ.get(cfg.api_key_env))
    print(f"LLM: model={cfg.model} base_url={cfg.base_url} api_key={'set' if has_key else 'NOT SET (' + cfg.api_key_env + ')'}")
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


def cmd_eval(args) -> int:
    tasks = load_tasks(ids=args.tasks, limit=args.limit)
    name = args.name or f"{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}"
    out = RUNS_DIR / name
    cfg = EvalConfig(
        mode=args.mode,
        samples=args.n,
        workers=args.j,
        with_synth=not args.no_synth,
        agent=AgentConfig(max_turns=args.max_turns),
        context=ContextConfig(elide_old_tool_outputs=not args.no_elide),
    )
    llm_cfg = _llm_cfg(args)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(
        json.dumps({"argv": sys.argv[1:], "model": llm_cfg.model, "base_url": llm_cfg.base_url,
                    "temperature": llm_cfg.temperature, "tasks": [t.id for t in tasks]}, indent=2)
    )
    summary = evaluate(lambda: LLMClient(llm_cfg), tasks, out, cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nresults: {out}")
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
    sp.add_argument("-n", type=int, default=1, help="samples per task (for pass@k)")
    sp.add_argument("-j", type=int, default=4, help="parallel workers")
    sp.add_argument("--name", help="run name under runs/")
    sp.add_argument("--no-synth", action="store_true")
    sp.add_argument("--no-elide", action="store_true", help="ablation: disable old tool output elision")
    llm_args(sp)

    args = p.parse_args(argv)
    try:
        return {"doctor": cmd_doctor, "solve": cmd_solve, "eval": cmd_eval}[args.cmd](args)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
