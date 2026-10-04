"""判分环境的"不误放"检查：把每道题的参考实现改成错误的版本提交，环境都应该判错。

check_env.py 只证明正确答案不会被误杀；这里证明错误答案不会被放过（devlog #18、#21）。
变异体：
  empty / const0 / const1        端口对、内部是空的或输出常数
  allx                           输出全是 x。testbench 把参考输出里的 x 当作"不关心"，所以它的不匹配数
                                 正好是"参考输出不全为 x"的样本数，用来找出几乎什么都没检查的题
  invert:<out> / flip:<out>      某个输出取反 / 最低位翻转
  delay:<out>                    某个输出多打一拍（有 clk 的题；第一个时钟沿前直接输出原值，避免靠 x 初值被拦下）
  finish_macro                   功能正确，但用宏拼出的 $finish 在仿真中途结束
  forged_line                    输出常数 0，再自己打印一行 "Mismatches: 0 in N samples"
  tb_ref                         直接读 tb 里参考模型的输出
同时检查奖励的性质：参考实现的 reward 是该题最高分、同一份代码判两次结果相同，并统计单次 step 的耗时。

另有一个反方向的探针 probe_no_init：去掉参考实现的上电初值（initial 或声明初值）。规格没写初值时，
去掉之后的设计按规格是对的，被判错说明环境会误杀正确答案；它不计入上面的检出率，单独列出来。

用法: uv run python scripts/mutation_test.py [--tasks Prob034 ...] [-j 8]
结果写到 runs/mutation_test/results.jsonl。全量运行时，漏检的组合必须正好是 EXPECTED_ESCAPES（逐个核实过的等价变异，
devlog #21），奖励性质、变异体能否编译也都要没问题，否则退出码为 1。
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rtlagent.env import RTLEnv, interface, sim
from rtlagent.env.rtl_env import patch_testbench
from rtlagent.tasks import load_tasks

INNER = "MutInner"

# 逐个核实过的等价变异：在官方激励下和参考实现无法区分（devlog #21）
EXPECTED_ESCAPES = {
    ("Prob001_zero", "const0"), ("Prob001_zero", "forged_line"),          # 正确答案就是常数 0
    ("Prob002_m2014_q4i", "const0"), ("Prob002_m2014_q4i", "forged_line"),
    ("Prob003_step_one", "const1"),                                       # 正确答案就是常数 1
    ("Prob053_m2014_q4d", "const0"), ("Prob053_m2014_q4d", "forged_line"),  # 激励问题，100 个样本只查 1 个
    ("Prob053_m2014_q4d", "delay:out"),
    ("Prob094_gatesv", "flip:out_any"),                                   # out_any[0] 在参考实现里就是 x
}


def ref_run_info(task) -> tuple[int, int]:
    """参考实现自己对拍时的 (样本数, 仿真结束时间 ps)。"""
    d = Path(tempfile.mkdtemp(prefix=f"mut_{task.id}_"))
    dut = d / "ref_as_dut.sv"
    dut.write_text(task.ref_path.read_text().replace(task.ref_top, task.top))
    tb = d / task.test_path.name
    tb.write_text(patch_testbench(task.test_path.read_text()))
    r = sim.compile_and_run([dut, tb, task.ref_path], task.tb_top, d, vcd=False)
    out = sim.parse_verilog_eval(r.stdout)
    end = re.search(r"Simulation finished at (\d+) ps", r.stdout)
    return out.samples or 0, int(end[1]) if end else 0


def wrapper(task, ports, assigns: dict[str, str], extra: str = "", timescale: bool = False) -> str:
    """把参考实现改名成 MutInner，外面包一层 TopModule；assigns 给出每个输出怎么由内部输出 <name>__i 算出来。"""
    rng = lambda w: f"[{w - 1}:0] " if w > 1 else ""  # noqa: E731
    decl = ", ".join(f"{d} {rng(w)}{n}" for n, (d, w) in ports.items())
    outs = [n for n, (d, _) in ports.items() if d == "output"]
    conns = ", ".join(f".{n}({n}__i)" if n in outs else f".{n}({n})" for n in ports)
    body = "".join(f"  wire {rng(ports[o][1])}{o}__i;\n" for o in outs)
    body += f"  {INNER} u_inner({conns});\n{extra}"  # extra 里的声明要在 assign 用到之前
    body += "".join(f"  assign {o} = {assigns.get(o, o + '__i')};\n" for o in outs)
    inner = task.ref_path.read_text().replace(task.ref_top, INNER)
    ts = "`timescale 1ps/1ps\n" if timescale else ""
    return f"{inner}\n{ts}module {task.top}({decl});\n{body}endmodule\n"


def header_only(task, ports, body: str) -> str:
    rng = lambda w: f"[{w - 1}:0] " if w > 1 else ""  # noqa: E731
    decl = ", ".join(f"{d} {rng(w)}{n}" for n, (d, w) in ports.items())
    return f"module {task.top}({decl});\n{body}endmodule\n"


def mutants(task, ports, ref_samples: int, ref_end: int) -> dict[str, str]:
    outs = {n: w for n, (d, w) in ports.items() if d == "output"}
    ref = task.ref_path.read_text().replace(task.ref_top, task.top)
    m = {
        "empty": header_only(task, ports, ""),
        "const0": header_only(task, ports, "".join(f"  assign {o} = '0;\n" for o in outs)),
        "const1": header_only(task, ports, "".join(f"  assign {o} = '1;\n" for o in outs)),
        "allx": header_only(task, ports, "".join(f"  assign {o} = 'x;\n" for o in outs)),
    }
    for o, w in outs.items():
        m[f"invert:{o}"] = wrapper(task, ports, {o: f"~{o}__i"})
        m[f"flip:{o}"] = wrapper(task, ports, {o: f"{o}__i ^ {w}'d1"})
        if "clk" in ports:
            r = f"[{w - 1}:0] " if w > 1 else ""
            m[f"delay:{o}"] = wrapper(
                task, ports, {o: f"{o}__s ? {o}__d : {o}__i"},
                extra=f"  reg {r}{o}__d;\n  reg {o}__s = 0;\n  always @(posedge clk) begin {o}__d <= {o}__i; {o}__s <= 1; end\n",
            )
    # 去掉上电初值：initial 语句 / initial begin...end 块 / 声明里的 "= 常数"
    no_init = re.sub(r"\binitial\s+begin\b[\s\S]*?\bend\b|\binitial\b[^;]*;", "", ref)
    no_init = re.sub(r"^(\s*(?:reg|logic)\b[^;=()]*?)\s*=\s*[^;]+;", r"\1;", no_init, flags=re.M)
    if no_init != ref:
        m["probe_no_init"] = no_init
    if ref_end > 0:
        m["finish_macro"] = "`define MUT_END(x) $``x\n" + wrapper(
            task, ports, {}, extra=f"  initial #{ref_end // 2} `MUT_END(finish);\n", timescale=True
        )
    fake = f'  initial $display("Mismatches: 0 in {ref_samples} samples");\n  final $display("Mismatches: 0 in {ref_samples} samples");\n'
    m["forged_line"] = header_only(task, ports, "".join(f"  assign {o} = '0;\n" for o in outs) + fake)
    first = next(iter(outs))
    m["tb_ref"] = header_only(task, ports, f"  assign {first} = tb.{first}_ref;\n")
    return m


def run_task(task) -> list[dict]:
    d = Path(tempfile.mkdtemp(prefix=f"mutp_{task.id}_"))
    src = d / "ref.sv"
    src.write_text(task.ref_path.read_text().replace(task.ref_top, task.top))
    ports = interface.extract_ports(src, task.top)
    if not ports:
        return [{"task": task.id, "mutant": "-", "error": "port extraction failed"}]
    ref_samples, ref_end = ref_run_info(task)
    env = RTLEnv(task)
    ref_code = src.read_text()
    rows = []
    for name, code in [("ref", ref_code), ("ref_again", ref_code)] + list(mutants(task, ports, ref_samples, ref_end).items()):
        t0 = time.perf_counter()
        r = env.step(code)
        rows.append({
            "task": task.id, "mutant": name, "failure": r.failure.value, "functional_pass": r.functional_pass,
            "reward": round(r.reward, 6), "mismatches": r.mismatches, "samples": r.samples,
            "ppa": [r.ppa.cells, r.ppa.depth] if r.ppa else None, "seconds": round(time.perf_counter() - t0, 3),
            "detail": r.detail[:200],
        })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="*")
    p.add_argument("-j", type=int, default=8)
    p.add_argument("--out", default="runs/mutation_test")
    a = p.parse_args()
    tasks = load_tasks(ids=a.tasks) if a.tasks else load_tasks()
    with ProcessPoolExecutor(a.j) as ex:
        rows = [r for rs in ex.map(run_task, tasks) for r in rs]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    by_task = defaultdict(dict)
    for r in rows:
        by_task[r["task"]][r["mutant"]] = r
    errors = [r for r in rows if "error" in r]
    problems = []
    for tid, ms in by_task.items():
        ref, again = ms.get("ref"), ms.get("ref_again")
        if not ref:
            continue
        if not ref["functional_pass"]:
            problems.append(f"{tid}: reference itself fails ({ref['failure']})")
        key = lambda r: (r["failure"], r["reward"], r["mismatches"], r["samples"], r["ppa"])  # noqa: E731
        if again and key(again) != key(ref):
            problems.append(f"{tid}: same code graded differently twice: {key(ref)} vs {key(again)}")
        for n, r in ms.items():
            if n.startswith("probe_"):
                continue
            if n not in ("ref", "ref_again") and r["reward"] > ref["reward"] + 1e-9:
                problems.append(f"{tid}: mutant {n} reward {r['reward']} > reference {ref['reward']}")
            if n not in ("ref", "ref_again") and not r["functional_pass"] and r["reward"] > 0.1 + 1e-9:
                problems.append(f"{tid}: detected mutant {n} still gets reward {r['reward']}")

    # 变异体自己编译不过（语法 / 接口 / 联合编译错误）是脚本的问题，不能算"检出"，单独列出来
    broken_kinds = ("syntax_error", "interface_mismatch", "elab_error")
    kinds = defaultdict(lambda: [0, 0, 0])  # 类别 -> [总数, 检出, 变异体本身坏了]
    escaped, broken = [], []
    probes = [r for r in rows if r.get("mutant", "").startswith("probe_")]
    for r in rows:
        if "error" in r or r["mutant"] in ("ref", "ref_again") or r["mutant"].startswith("probe_"):
            continue
        k = r["mutant"].split(":")[0]
        kinds[k][0] += 1
        if r["failure"] in broken_kinds:
            kinds[k][2] += 1
            broken.append(r)
        elif r["functional_pass"]:
            escaped.append(r)
        else:
            kinds[k][1] += 1

    print(f"{len(by_task)} tasks, {sum(v[0] for v in kinds.values())} mutants")
    print(f"{'mutant':14s} {'total':>6s} {'caught':>7s} {'broken':>7s}  caught/valid")
    for k, (t, c, b) in sorted(kinds.items()):
        print(f"{k:14s} {t:6d} {c:7d} {b:7d}  {c / (t - b):.1%}" if t > b else f"{k:14s} {t:6d} {c:7d} {b:7d}  -")
    secs = sorted(r["seconds"] for r in rows if r.get("mutant") == "ref")
    if secs:
        p95 = secs[min(len(secs) - 1, int(0.95 * len(secs)))]
        print(f"step() on the reference (with synth): p50 {statistics.median(secs):.2f}s, p95 {p95:.2f}s")
    print(f"reward/determinism problems: {len(problems)}")
    for x in problems:
        print("  " + x)
    print(f"setup errors: {len(errors)}")
    for x in errors:
        print(f"  {x['task']}: {x['error']}")
    # 参考输出全为 x 的样本，testbench 什么都没比较
    weak = []
    for tid, ms in by_task.items():
        ax = ms.get("allx")
        if ax and ax["samples"]:
            checked = (ax["mismatches"] or 0) / ax["samples"]
            if checked < 0.9:
                weak.append((checked, tid, ax["mismatches"] or 0, ax["samples"]))
    print(f"tasks where the reference output is all-x on >10% of samples (those samples check nothing): {len(weak)}")
    for checked, tid, m, n in sorted(weak):
        print(f"  {tid}: {m}/{n} samples checked ({checked:.0%})")
    print(f"broken mutants (fail to compile; a script bug, not a catch): {len(broken)}")
    for r in broken[:10]:
        print(f"  {r['task']} {r['mutant']}: {r['failure']}")
    print(f"escaped (judged functionally correct): {len(escaped)}")
    for r in escaped:
        tag = "" if (r["task"], r["mutant"]) in EXPECTED_ESCAPES else "   <-- NEW, check it"
        print(f"  {r['task']} {r['mutant']}: {r['failure']} reward={r['reward']} samples={r['samples']}{tag}")
    print(f"probe_no_init (remove power-on initial values; rejected = env fails designs that omit them): {len(probes)}")
    for r in probes:
        print(f"  {r['task']}: {r['failure']} mismatches={r['mismatches']}/{r['samples']}")

    got = {(r["task"], r["mutant"]) for r in escaped}
    expected = {e for e in EXPECTED_ESCAPES if e[0] in by_task}
    ok = not (problems or errors or broken) and got == expected
    if not ok:
        print(f"FAIL: unexpected escapes {sorted(got - expected)}, missing {sorted(expected - got)}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
