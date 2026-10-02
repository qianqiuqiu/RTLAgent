"""分析一次评测运行：调用错误、失败归因、截断、token 分布。

用法: uv run python scripts/analyze_run.py single_full [--show 5]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

RUNS = Path("runs")


def short_error(err: str) -> str:
    # "BadRequestError: Error code: 400 - {...'message': 'xxx'...}" -> 错误类型 + 状态码
    head = err.split(" - ", 1)[0]
    return head[:120]


def signature(msg: str) -> str:
    """把具体信号名、位宽等替换掉，便于按"错误类型"聚类。"""
    msg = re.sub(r"'[^']*'|`[^']*'", "'X'", msg)
    return re.sub(r"\d+", "N", msg)[:100]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--show", type=int, default=5, help="每类失败展示几道题的细节")
    args = p.parse_args()
    run = RUNS / args.run
    rows = [json.loads(ln) for ln in (run / "results.jsonl").read_text().splitlines() if ln.strip()]
    print(f"== {run}: {len(rows)} samples")

    # 1. 基础设施错误
    errs = [r for r in rows if r.get("stop_reason") in ("error", "aborted")]
    if errs:
        print(f"\n## API errors: {len(errs)}  (fix, then: rtlagent eval ... --name {args.run} --resume)")
        for e, n in Counter(short_error(r.get("error") or r["stop_reason"]) for r in errs).most_common():
            print(f"  {n:4d}  {e}")

    # 2. 失败归因
    print("\n## failure distribution")
    by_fail: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_fail[r["failure"]].append(r)
    for f, rs in sorted(by_fail.items(), key=lambda kv: -len(kv[1])):
        print(f"  {len(rs):4d}  {f}")

    # 3. 截断与 token
    fin = Counter(r.get("finish_reason") for r in rows if r.get("finish_reason"))
    if fin:
        print(f"\n## finish_reason: {dict(fin)}")
    comp = [r["completion_tokens"] for r in rows if r.get("completion_tokens")]
    if comp:
        print(
            f"## completion tokens: mean={statistics.mean(comp):.0f} median={statistics.median(comp):.0f} "
            f"max={max(comp)}"
        )
    reas = [r["reasoning_chars"] for r in rows if r.get("reasoning_chars")]
    if reas:
        print(f"## thinking mode ON for {len(reas)} samples: mean reasoning {statistics.mean(reas):.0f} chars")

    # 4. 每类模型失败的细节
    for f in ("syntax_error", "interface_mismatch", "elab_error", "sim_timeout", "func_mismatch", "synth_error"):
        rs = by_fail.get(f, [])
        if not rs:
            continue
        print(f"\n## {f} ({len(rs)})")
        for r in rs[: args.show]:
            res = r.get("result") or {}
            diag = "; ".join(d["message"] for d in res.get("diagnostics", [])[:2])
            extra = res.get("output_hints") or diag or res.get("detail", "")[:150]
            trunc = "  [TRUNCATED]" if r.get("finish_reason") == "length" else ""
            print(f"  {r['task_id']}{trunc}: {extra}")
        if len(rs) > args.show:
            print(f"  ... {len(rs) - args.show} more")
        if f in ("syntax_error", "elab_error"):
            sigs = Counter(
                signature(((r.get("result") or {}).get("diagnostics") or [{"message": "?"}])[0]["message"]) for r in rs
            )
            print("  by error type:")
            for sig, n in sigs.most_common():
                print(f"    {n:3d}  {sig}")


if __name__ == "__main__":
    main()
