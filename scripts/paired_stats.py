"""M1 配对统计：每题通过率取样本均值，两两配对差做按题 bootstrap 的 95% CI + 符号检验，并报每题 token。

用法: uv run python scripts/paired_stats.py main_single_nothink main_single_full main_agent_v4 [--drop Prob095 ...]
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import defaultdict
from math import comb
from pathlib import Path

RUNS = Path("runs")


def load(name: str, drop: list[str]) -> dict[str, dict]:
    per: dict[str, list[dict]] = defaultdict(list)
    for ln in (RUNS / name / "results.jsonl").read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            if not any(r["task_id"].startswith(d) for d in drop):
                per[r["task_id"]].append(r)
    return {
        t: {
            "pass": sum(bool(r["functional_pass"]) for r in rs) / len(rs),
            "prompt": sum(r["prompt_tokens"] for r in rs) / len(rs),
            "completion": sum(r["completion_tokens"] for r in rs) / len(rs),
            "errors": sum(bool(r.get("error")) for r in rs),
            "n": len(rs),
        }
        for t, rs in per.items()
    }


def sign_test(diffs: list[float]) -> float:
    pos, neg = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def bootstrap_ci(diffs: list[float], b: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(b))
    return means[int(0.025 * b)], means[int(0.975 * b) - 1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--drop", nargs="*", default=[], metavar="PREFIX", help="drop these tasks (sensitivity analysis)")
    args = p.parse_args()
    data = {r: load(r, args.drop) for r in args.runs}
    common = sorted(set.intersection(*(set(d) for d in data.values())))
    print(f"{len(common)} common tasks" + (f" (dropped {args.drop})" if args.drop else ""))
    print(f"\n{'run':24s} {'pass@1':>8s} {'prompt/sample':>14s} {'compl/sample':>13s} {'samples':>8s} {'api errors':>10s}")
    for r, d in data.items():
        m = lambda k: sum(d[t][k] for t in common) / len(common)  # noqa: E731
        ns = sum(d[t]["n"] for t in common)
        print(f"{r:24s} {m('pass'):8.3f} {m('prompt'):14.0f} {m('completion'):13.0f} {ns:8d} {sum(d[t]['errors'] for t in common):10d}")
    print(f"\n{'A - B':44s} {'mean diff':>10s} {'95% CI':>20s} {'sign p':>8s}  (+A only / +B only / tie)")
    for a, b in itertools.combinations(args.runs, 2):
        diffs = [data[a][t]["pass"] - data[b][t]["pass"] for t in common]
        lo, hi = bootstrap_ci(diffs)
        print(
            f"{a + ' - ' + b:44s} {sum(diffs) / len(diffs):+10.3f} [{lo:+.3f}, {hi:+.3f}] {sign_test(diffs):8.3f}"
            f"  {sum(d > 0 for d in diffs)} / {sum(d < 0 for d in diffs)} / {sum(d == 0 for d in diffs)}"
        )


if __name__ == "__main__":
    main()
