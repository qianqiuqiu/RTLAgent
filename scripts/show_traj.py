"""把一条 agent 轨迹整理成按轮次的摘要，用来看 agent 卡在哪里。

用法: uv run python scripts/show_traj.py agent_try Prob045 [--full]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RUNS = Path("runs")


def _short(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 3] + "..."


def _args_summary(name: str, raw: str) -> str:
    try:
        a = json.loads(raw or "{}")
    except ValueError:
        return f"<bad json> {_short(raw, 60)}"
    if name in ("write_file",):
        return f"{a.get('path')} ({(a.get('content') or '').count(chr(10)) + 1} lines)"
    if name == "edit_file":
        return f"{a.get('path')}: {_short(a.get('old', ''), 40)!r} -> {_short(a.get('new', ''), 40)!r}"
    if name == "simulate":
        return f"{a.get('files')}"
    if name == "inspect_wave":
        return f"{a.get('signals')} @ [{a.get('start')}, {a.get('end')}]"
    return _short(json.dumps(a, ensure_ascii=False), 80)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("task", help="task id 或前缀，例如 Prob045")
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--full", action="store_true", help="显示工具输出全文")
    args = p.parse_args()

    tdir = RUNS / args.run / "trajectories"
    hits = sorted(tdir.glob(f"{args.task}*__s{args.sample}.jsonl"))
    if not hits:
        raise SystemExit(f"no trajectory for {args.task} in {tdir}")
    events = [json.loads(ln) for ln in hits[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"== {hits[0]}")

    turn = 0
    for e in events:
        ev = e["event"]
        if ev == "llm":
            turn = e.get("turn", turn + 1)
            print(f"\n--- turn {turn}  prompt={e.get('prompt_tokens')} completion={e.get('completion_tokens')}"
                  f"  view≈{e.get('est_view_tokens')}")
        elif ev == "message":
            m = e["message"]
            if m["role"] == "assistant":
                if m.get("content"):
                    print(f"  [think] {_short(m['content'], 300)}")
                for c in m.get("tool_calls") or []:
                    f = c["function"]
                    print(f"  > {f['name']}({_args_summary(f['name'], f['arguments'])})")
            elif m["role"] == "tool":
                body = m.get("content") or ""
                if args.full:
                    print("    " + body.replace("\n", "\n    "))
                else:
                    lines = [ln for ln in body.splitlines() if ln.strip()][:4]
                    for ln in lines:
                        print(f"    | {_short(ln, 160)}")
            elif m["role"] == "user" and turn > 0:
                print(f"  [user] {_short(m['content'], 200)}")
        elif ev == "end":
            res = e.get("result") or {}
            print(f"\n== end: {e.get('stop_reason')}, turns={e.get('turns')}, tools={e.get('tool_calls')}")
            print(f"   hidden eval: {res.get('failure')}  reward={res.get('reward')}  hints={res.get('output_hints')}")
            print(f"   context: {e.get('context_stats')}")


if __name__ == "__main__":
    main()
