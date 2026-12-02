"""export_traj 不能把隐藏判分信息带进训练数据。用合成的运行目录测，不依赖真实运行。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from rtlagent.tasks import load_tasks
from rtlagent.tools import default_registry

from .conftest import needs_data

pytestmark = needs_data

_spec = importlib.util.spec_from_file_location("export_traj", Path(__file__).resolve().parents[1] / "scripts" / "export_traj.py")
export_traj = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export_traj)

TASK = "Prob034_dff8"
TOOLS = default_registry().names()
HIDDEN = {"failure": "none", "reward": 1.0, "mismatches": 0, "samples": 228, "output_hints": {}, "functional_pass": True}


def traj_events(task_id: str, ws: str, *, tool_extra: str = "", assistant_extra: str = "") -> list[dict]:
    """一条以 submit 结束的轨迹，和真实轨迹同样的事件结构（含带完整判分结果的 tool / end 事件）。"""
    msgs = [
        {"role": "system", "content": "You are an RTL engineer."},
        {"role": "user", "content": "## Specification\nbuild a dff"},
        {"role": "assistant", "content": assistant_extra, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "simulate", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": f"{ws}tb.sv:64: $finish called at 100 (1ps)\n{tool_extra}"},
        {"role": "assistant", "content": "ok", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "submit", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "submitted. hidden evaluation: none, reward=1.000"},
    ]
    ev = [{"event": "start", "task_id": task_id, "tools": TOOLS}]
    ev += [{"event": "message", "message": m} for m in msgs]
    ev.append({"event": "tool", "name": "submit", "data": HIDDEN})
    ev.append({"event": "end", "result": HIDDEN})
    return ev


def make_run(root: Path, name: str, rows: list[dict], trajs: dict[str, list[dict]]) -> None:
    d = root / name
    (d / "trajectories").mkdir(parents=True)
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for tag, ev in trajs.items():
        (d / "trajectories" / f"{tag}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))


def row(task_id: str, sample: int = 0, *, failure="none", stop="submitted", mode="agent") -> dict:
    return {"task_id": task_id, "sample": sample, "mode": mode, "failure": failure, "functional_pass": failure == "none", "stop_reason": stop, "prompt_tokens": 100 + sample}


def run_export(tmp_path: Path, runs: list[str], *extra: str) -> tuple[dict, Path]:
    out = tmp_path / "out"
    m = export_traj.main(["--runs-dir", str(tmp_path / "runs"), "--out", str(out), "--runs", *runs, "--single-runs", *extra])
    return m, out


def read(out: Path, name: str) -> list[dict]:
    return [json.loads(ln) for ln in (out / name).read_text().splitlines() if ln.strip()]


@pytest.fixture
def runs(tmp_path):
    r = tmp_path / "runs"
    r.mkdir()
    return r


def test_exports_only_passing_submitted_and_strips_hidden_info(tmp_path, runs):
    ws = f"/Users/me/proj/runs/r1/workspaces/{TASK}__s0/"
    other = "Prob001_zero"
    make_run(
        runs, "r1",
        [row(TASK), row(other, failure="func_mismatch"), row("Prob002_m2014_q4i", stop="auto_submitted"), row("Prob003_step_one", mode="single")],
        {f"{TASK}__s0": traj_events(TASK, ws)},
    )
    m, out = run_export(tmp_path, ["r1"])
    sft = read(out, "sft.jsonl")
    assert len(sft) == 1 and sft[0]["meta"]["task_id"] == TASK
    msgs = sft[0]["messages"]
    assert msgs[-1] == {"role": "tool", "tool_call_id": "c2", "content": "submitted."}
    assert msgs[3]["content"].startswith("tb.sv:64")           # 本机路径被去掉，工作区相对路径保留
    text = json.dumps(msgs)
    for bad in export_traj.FORBIDDEN_SUBSTRINGS:
        assert bad not in text, bad
    assert [t["function"]["name"] for t in sft[0]["tools"]] == TOOLS
    # 不读 tool / end 事件，所以 submit 的完整判分结果不会进来
    assert '"samples": 228' not in text and "mismatches" not in text
    assert m["sft"]["dropped"] == {"hidden test not passed": 1, "did not end with submit": 1, "not an agent run": 1}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tool_extra": "reward=1.000"},                        # 回执文字漏在别处
        {"tool_extra": "see /workspaces/x"},                   # 路径
        {"assistant_extra": '{"functional_pass": true}'},      # 判分字段名
    ],
)
def test_leak_check_drops_trajectory(tmp_path, runs, kwargs):
    make_run(runs, "r1", [row(TASK)], {f"{TASK}__s0": traj_events(TASK, "", **kwargs)})
    m, out = run_export(tmp_path, ["r1"])
    assert read(out, "sft.jsonl") == []
    assert m["sft"]["dropped"] == {"leak check failed": 1}
    assert m["leak_drops"][0]["task_id"] == TASK


def test_hidden_testbench_line_in_trajectory_is_a_leak(tmp_path, runs):
    t = load_tasks(ids=["Prob034"])[0]
    spec = {" ".join(ln.split()) for ln in t.spec.splitlines()}
    long_line = next(
        " ".join(ln.split()) for ln in t.test_path.read_text().splitlines()
        if len(" ".join(ln.split())) >= export_traj.MIN_LEAK_LINE and " ".join(ln.split()) not in spec
    )
    make_run(runs, "r1", [row(TASK)], {f"{TASK}__s0": traj_events(TASK, "", tool_extra=long_line)})
    m, out = run_export(tmp_path, ["r1"])
    assert read(out, "sft.jsonl") == [] and m["sft"]["dropped"] == {"leak check failed": 1}


def test_exclusions_apply_to_sft_rl_and_failures(tmp_path, runs):
    make_run(runs, "r1", [row(TASK), row("Prob001_zero", failure="func_mismatch")], {f"{TASK}__s0": traj_events(TASK, "")})
    make_run(runs, "evalrun", [row("Prob001_zero", mode="single")], {})
    out = tmp_path / "out"
    export_traj.main([
        "--runs-dir", str(runs), "--out", str(out), "--runs", "r1", "--single-runs",
        "--exclude-tasks", "Prob034", "--exclude-tasks-from", "evalrun",
    ])
    assert read(out, "sft.jsonl") == []
    assert read(out, "failures.jsonl") == []
    ids = {r["task_id"] for r in read(out, "rl_prompts.jsonl")}
    assert TASK not in ids and "Prob001_zero" not in ids


def test_rl_prompts_have_no_hidden_files_and_skip_flagged(tmp_path, runs):
    make_run(runs, "r1", [row(TASK)], {f"{TASK}__s0": traj_events(TASK, "")})
    m, out = run_export(tmp_path, ["r1"])
    rl = read(out, "rl_prompts.jsonl")
    ids = {r["task_id"] for r in rl}
    assert not any(i.startswith(p) for i in ids for p in export_traj.FLAGGED_TASKS)
    assert all(set(r) == {"task_id", "prompt"} for r in rl)   # 只有题号和提示，没有判分元信息
    assert all(r["prompt"][0]["role"] == "user" for r in rl)
    tasks = {t.id: t for t in load_tasks()}
    assert not any(tasks[r["task_id"]].ref_path.name in json.dumps(r) for r in rl)


def test_failures_set_counts_by_category_and_keeps_single_completion(tmp_path, runs):
    rows = [row("Prob001_zero", mode="single", failure="syntax_error"), row("Prob002_m2014_q4i", mode="single", failure="func_mismatch"), row("Prob003_step_one", mode="single", stop="error", failure="no_result")]
    trajs = {
        f"{r['task_id']}__s0": [{"event": "message", "message": {"role": "assistant", "content": f"code for {r['task_id']}"}}]
        for r in rows
    }
    make_run(runs, "s1", rows, trajs)
    make_run(runs, "r1", [row(TASK)], {f"{TASK}__s0": traj_events(TASK, "")})
    m, out = run_export(tmp_path, ["r1"], "s1")
    assert m["failures"]["by_mode_and_category"] == {"single/syntax_error": 1, "single/func_mismatch": 1, "single/infra_error": 1}
    fails = {f["task_id"]: f for f in read(out, "failures.jsonl")}
    assert fails["Prob001_zero"]["completion"] == "code for Prob001_zero"
    assert "completion" not in fails["Prob003_step_one"]      # 调用失败的样本没有可用回复
    stats = json.loads((out / "rl_task_stats.json").read_text())
    assert stats["Prob001_zero"]["pass_rate"] == 0.0 and "Prob003_step_one" not in stats
