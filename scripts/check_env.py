"""环境自检：把每道题的参考实现当作 DUT 提交，应当全部 functional pass。

用于验证 RTLEnv 本身没有误判（评测环境的 bug 会直接污染 RL 奖励）。
用法: uv run python scripts/check_env.py [--limit N] [--no-synth] [-j 8]
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from rtlagent.env import RTLEnv
from rtlagent.tasks import load_tasks


def check(task):
    env = RTLEnv(task, with_synth=ARGS.synth)
    code = task.ref_path.read_text().replace(task.ref_top, task.top)
    r = env.step(code)
    return task.id, r.failure.value, r.reward, env._ref_ports is not None, r.detail or [str(d) for d in r.diagnostics][:2]


def main():
    tasks = load_tasks(limit=ARGS.limit)
    with ProcessPoolExecutor(ARGS.j) as ex:
        rows = list(ex.map(check, tasks))
    cnt = Counter(r[1] for r in rows)
    no_ports = [r[0] for r in rows if not r[3]]
    for tid, failure, reward, _, detail in rows:
        if failure != "none":
            print(f"  {tid}: {failure} {detail}")
    print(f"{len(rows)} tasks: {dict(cnt)}")
    print(f"port extraction unavailable for {len(no_ports)} refs: {no_ports[:10]}")


p = argparse.ArgumentParser()
p.add_argument("--limit", type=int)
p.add_argument("--no-synth", dest="synth", action="store_false")
p.add_argument("-j", type=int, default=8)
ARGS = p.parse_args()

if __name__ == "__main__":
    main()
