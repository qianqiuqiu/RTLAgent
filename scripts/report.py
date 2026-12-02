"""从 runs/ 重算 README 里的表和图（README 里的每个数字都能用这个脚本复现，见 README 末尾“数字来源”）。

用法:
  uv run python scripts/report.py trust                      # 环境可信度：变异检出率、耗时（读 runs/mutation_test）
  uv run python scripts/report.py runs single_full single_nothink     # 逐个运行的汇总行（重算，不读 summary.json）
  uv run python scripts/report.py main single_nothink single_full agent_v4_heldout+agent_v4_heldout2   # + 合并题集不相交的运行
  uv run python scripts/report.py main main_single_nothink main_single_full main_agent_v4 \
        [--drop Prob095 Prob153 Prob031] [--svg docs/img/main.svg]   # M1 主结果：每题 token、95% CI、配对差、图

统计方法和 scripts/paired_stats.py 完全一致（每题通过率取样本均值、按题 bootstrap、符号检验），这里直接复用它的函数。
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import paired_stats
from paired_stats import RUNS, bootstrap_ci, sign_test


def load(name: str, drop: list[str]) -> dict[str, dict]:
    """和 paired_stats.load 一样；运行名可以用 + 连接，把几个题集不相交的运行合并成一个（如 agent_v4_heldout+agent_v4_heldout2）。"""
    merged: dict[str, dict] = {}
    for part in name.split("+"):
        merged |= paired_stats.load(part, drop)
    return merged


def trust() -> None:
    rows = [json.loads(ln) for ln in (RUNS / "mutation_test" / "results.jsonl").read_text().splitlines() if ln.strip()]
    kinds = defaultdict(lambda: [0, 0])
    for r in rows:
        k = r["mutant"].split(":")[0]
        if k in ("ref", "ref_again", "probe_no_init"):
            continue
        kinds[k][0] += 1
        kinds[k][1] += not r["functional_pass"]  # 和 mutation_test.py 一致：按功能判分，synth_error 但功能通过的算漏检
    print("| 变异 | 总数 | 检出 |\n|---|---|---|")
    for k, (n, d) in sorted(kinds.items()):
        print(f"| {k} | {n} | {d} ({d / n:.1%}) |")
    n, d = sum(v[0] for v in kinds.values()), sum(v[1] for v in kinds.values())
    print(f"| **合计** | **{n}** | **{d}**（漏检 {n - d} 个，逐个核实全是等价变异，见 devlog #21） |")
    ref = [r for r in rows if r["mutant"] == "ref"]
    print(f"\n参考实现 reward=1.0 的题数: {sum(r['reward'] == 1.0 for r in ref)}/{len(ref)}")
    secs = sorted(r["seconds"] for r in ref)
    print(f"step 耗时（参考实现，含综合）: p50 {statistics.median(secs):.2f}s, p95 {secs[min(len(secs) - 1, int(0.95 * len(secs)))]:.2f}s（{len(secs)} 次）")


def ci_mean(xs: list[float], b: int = 10000, seed: int = 0) -> tuple[float, float]:
    """单个运行的均值的 95% CI：对 xs（每题的值）做 bootstrap。直接复用 paired_stats.bootstrap_ci（它对均值 bootstrap）。"""
    return bootstrap_ci(xs, b, seed)


def runs_table(names: list[str], drop: list[str], only: list[str] | None = None) -> None:
    print("| 运行 | 题数 | 样本数 | pass@1 | 95% CI | prompt/样本 | 输出/样本 |\n|---|---|---|---|---|---|---|")
    for name in names:
        d = load(name, drop)
        ts = sorted(d) if only is None else only
        p = [d[t]["pass"] for t in ts]
        lo, hi = ci_mean(p)
        m = lambda k: sum(d[t][k] for t in ts) / len(ts)  # noqa: E731
        print(
            f"| `{name}` | {len(ts)} | {sum(d[t]['n'] for t in ts)} | {sum(p) / len(p):.1%} "
            f"| [{lo:.1%}, {hi:.1%}] | {m('prompt'):,.0f} | {m('completion'):,.0f} |"
        )


def main_table(names: list[str], drop: list[str], svg: str | None) -> None:
    data = {n: load(n, drop) for n in names}
    common = sorted(set.intersection(*(set(d) for d in data.values())))
    errs = {n: sum(data[n][t]["errors"] for t in common) for n in names}
    print(f"{len(common)} 道公共题" + (f"（去掉 {' '.join(drop)}）" if drop else "") + f"；API 调用失败样本数: {errs}\n")
    runs_table(names, drop, common)
    print("\n| A − B | 平均差 | 95% CI | 符号检验 p | 只有 A 过 / 只有 B 过 / 相同 |\n|---|---|---|---|---|")
    for a, b in itertools.combinations(names, 2):
        diffs = [data[a][t]["pass"] - data[b][t]["pass"] for t in common]
        lo, hi = bootstrap_ci(diffs)
        sign = "跨 0" if lo <= 0 <= hi else "不跨 0"
        print(
            f"| `{a}` − `{b}` | {sum(diffs) / len(diffs):+.3f} | [{lo:+.3f}, {hi:+.3f}]（{sign}） | {sign_test(diffs):.3f} "
            f"| {sum(d > 0 for d in diffs)} / {sum(d < 0 for d in diffs)} / {sum(d == 0 for d in diffs)} |"
        )
    if svg:
        points = []
        for n in names:
            toks = sum(data[n][t]["prompt"] + data[n][t]["completion"] for t in common) / len(common)
            p = [data[n][t]["pass"] for t in common]
            lo, hi = ci_mean(p)
            points.append((n, toks, sum(p) / len(p), lo, hi))
        Path(svg).parent.mkdir(parents=True, exist_ok=True)
        Path(svg).write_text(render_svg(points, len(common)))
        print(f"\n图已写到 {svg}")


def render_svg(points: list[tuple[str, float, float, float, float]], n_tasks: int) -> str:
    """横轴每题 token（log10），纵轴 pass@1，竖线是按题 bootstrap 的 95% CI。纯 SVG，不依赖 matplotlib。"""
    W, H, L, R, T, B = 640, 400, 64, 24, 40, 56
    xs = [math.log10(p[1]) for p in points]
    x0, x1 = math.floor(min(xs) * 2) / 2 - 0.25, math.ceil(max(xs) * 2) / 2 + 0.25
    px = lambda v: L + (math.log10(v) - x0) / (x1 - x0) * (W - L - R)  # noqa: E731
    y0 = 0.5 if min(p[3] for p in points) > 0.5 else 0.0  # CI 都在 50% 以上时放大纵轴
    py = lambda v: T + (1 - (v - y0) / (1 - y0)) * (H - T - B)  # noqa: E731
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{W / 2}" y="22" text-anchor="middle" font-size="14">pass@1 vs tokens per task ({n_tasks} tasks, 95% CI over tasks)</text>',
        f'<line x1="{L}" y1="{py(y0)}" x2="{W - R}" y2="{py(y0)}" stroke="#444"/><line x1="{L}" y1="{py(y0)}" x2="{L}" y2="{py(1)}" stroke="#444"/>',
    ]
    for i in range(int(y0 * 10), 11, 1 if y0 else 2):
        v = i / 10
        out.append(f'<line x1="{L}" y1="{py(v)}" x2="{W - R}" y2="{py(v)}" stroke="#ddd"/><text x="{L - 8}" y="{py(v) + 4}" text-anchor="end">{v:.0%}</text>')
    e = math.ceil(x0)
    while e <= x1:
        x = L + (e - x0) / (x1 - x0) * (W - L - R)
        out.append(f'<line x1="{x}" y1="{py(y0)}" x2="{x}" y2="{py(y0) + 5}" stroke="#444"/><text x="{x}" y="{py(y0) + 20}" text-anchor="middle">{10**e:,.0f}</text>')
        e += 1
    out.append(f'<text x="{(L + W - R) / 2}" y="{H - 10}" text-anchor="middle">tokens per task (prompt + completion, log scale)</text>')
    xs_px: list[float] = []
    for i, (name, tok, p, lo, hi) in enumerate(points):
        x, c = px(tok), ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b"][i % 5]
        x += 7 * sum(abs(x - q) < 12 for q in xs_px)  # 横坐标几乎重合的点错开
        xs_px.append(x)
        out.append(f'<line x1="{x}" y1="{py(lo)}" x2="{x}" y2="{py(hi)}" stroke="{c}" stroke-width="2"/>')
        out.append(f'<line x1="{x - 5}" y1="{py(lo)}" x2="{x + 5}" y2="{py(lo)}" stroke="{c}" stroke-width="2"/><line x1="{x - 5}" y1="{py(hi)}" x2="{x + 5}" y2="{py(hi)}" stroke="{c}" stroke-width="2"/>')
        out.append(f'<circle cx="{x}" cy="{py(p)}" r="5" fill="{c}"/>')
        out.append(f'<text x="{x}" y="{py(lo) + 16}" text-anchor="middle" fill="{c}">{name.removeprefix("main_")} {p:.0%}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("trust")
    for name in ("runs", "main"):
        sp = sub.add_parser(name)
        sp.add_argument("names", nargs="+")
        sp.add_argument("--drop", nargs="*", default=[], metavar="PREFIX")
        if name == "main":
            sp.add_argument("--svg")
    a = ap.parse_args()
    if a.cmd == "trust":
        trust()
    elif a.cmd == "runs":
        runs_table(a.names, a.drop)
    else:
        main_table(a.names, a.drop, a.svg)


if __name__ == "__main__":
    main()
