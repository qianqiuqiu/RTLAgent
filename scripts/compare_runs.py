"""对比两次运行：逐题的通过情况变化、token 与轮数。

用法: uv run python scripts/compare_runs.py agent_try agent_v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RUNS = Path("runs")


def load(name: str) -> dict[str, dict]:
    rows = [json.loads(ln) for ln in (RUNS / name / "results.jsonl").read_text().splitlines() if ln.strip()]
    return {f"{r['task_id']}__s{r['sample']}": r for r in rows}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    args = p.parse_args()
    a, b = load(args.a), load(args.b)
    common = sorted(a.keys() & b.keys())
    if not common:
        raise SystemExit("no common samples")

    print(f"{'sample':40s} {args.a:>22s}   {args.b:>22s}   prompt tokens    turns")
    fixed = broken = 0
    for k in common:
        ra, rb = a[k], b[k]
        mark = ""
        if not ra["functional_pass"] and rb["functional_pass"]:
            mark, fixed = "  + fixed", fixed + 1
        elif ra["functional_pass"] and not rb["functional_pass"]:
            mark, broken = "  - broke", broken + 1
        print(
            f"{k:40s} {ra['failure']:>22s} → {rb['failure']:<22s} "
            f"{ra.get('prompt_tokens') or 0:>6} → {rb.get('prompt_tokens') or 0:<6} "
            f"{ra.get('turns') or 0:>2} → {rb.get('turns') or 0:<2}{mark}"
        )

    def tot(rs, key):
        return sum((r.get(key) or 0) for r in rs)

    ra_, rb_ = [a[k] for k in common], [b[k] for k in common]
    n = len(common)
    print(f"\n{n} common samples")
    print(f"pass:          {sum(r['functional_pass'] for r in ra_)} → {sum(r['functional_pass'] for r in rb_)}"
          f"   (fixed {fixed}, broke {broken})")
    pa, pb = tot(ra_, "prompt_tokens"), tot(rb_, "prompt_tokens")
    print(f"prompt tokens: {pa / n:.0f} → {pb / n:.0f} per sample ({(pb - pa) / pa * 100:+.0f}%)" if pa else "")
    print(f"turns:         {tot(ra_, 'turns') / n:.1f} → {tot(rb_, 'turns') / n:.1f} per sample")


if __name__ == "__main__":
    main()
