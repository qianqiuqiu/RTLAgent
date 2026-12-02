from __future__ import annotations

import json

import pytest

from rtlagent.agent import Agent
from rtlagent.memory import FileMemory

from .conftest import ScriptedLLM, needs_data, needs_eda
from .test_tools import GOOD


def test_recall_empty_when_no_file(tmp_path):
    assert FileMemory(tmp_path / "m.json").recall("spec") == ""


def test_add_caps_at_ten_and_drops_oldest(tmp_path):
    m = FileMemory(tmp_path / "m.json")
    for i in range(12):
        m.add(f"lesson {i}")
    items = m.items()
    assert len(items) == 10 and items[0] == "lesson 2" and items[-1] == "lesson 11"
    assert m.recall("").count("\n- ") == 9


def test_add_dedups(tmp_path):
    m = FileMemory(tmp_path / "m.json")
    m.add("a"); m.add("b"); m.add("a")
    assert m.items() == ["b", "a"]


def test_rejects_task_id(tmp_path):
    m = FileMemory(tmp_path / "m.json")
    with pytest.raises(ValueError):
        m.add("in Prob034 the output must be reg")
    assert not (tmp_path / "m.json").exists()


def test_frozen_record_never_writes(tmp_path):
    p = tmp_path / "m.json"
    FileMemory(p).add("declare outputs assigned in always blocks as reg")
    before = p.read_bytes()
    m = FileMemory(p, frozen=True, distill=lambda *a: "leak: hidden result failed")
    m.record("Prob001", [{"role": "user"}], {"result": {"passed": False}})
    assert p.read_bytes() == before
    with pytest.raises(RuntimeError):
        m.add("x")
    assert p.read_bytes() == before


def test_frozen_record_does_not_create_file(tmp_path):
    p = tmp_path / "m.json"
    FileMemory(p, frozen=True, distill=lambda *a: "x").record("t", [], {})
    assert not p.exists()


def test_unfrozen_record_uses_distill(tmp_path):
    p = tmp_path / "m.json"
    FileMemory(p, distill=lambda t, tr, o: "check reset polarity").record("t", [], {})
    assert json.loads(p.read_text()) == ["check reset polarity"]
    FileMemory(p).record("t", [], {})  # no distill: no-op
    assert json.loads(p.read_text()) == ["check reset polarity"]


@needs_eda
@needs_data
def test_agent_run_with_frozen_memory_leaves_file_unchanged(tmp_path, task):
    """端到端：冻结的经验被注入任务消息，agent 跑完（含 record 调用）后文件逐字节不变。"""
    p = tmp_path / "m.json"
    FileMemory(p).add("declare outputs assigned in always blocks as reg")
    before = p.read_bytes()
    llm = ScriptedLLM([[("write_file", {"path": "TopModule.sv", "content": GOOD})], [("submit", {})]])
    mem = FileMemory(p, frozen=True, distill=lambda *a: "should never be written")
    res = Agent(llm, memory=mem).run(task, tmp_path / "ws")
    assert res.result is not None
    assert "declare outputs assigned in always blocks as reg" in llm.seen[0][1]["content"]
    assert p.read_bytes() == before


@needs_eda
@needs_data
def test_single_mode_injects_lessons_and_baseline_prompt_unchanged(tmp_path, task):
    from rtlagent.env import RTLEnv
    from rtlagent.evaluate import run_single
    from rtlagent.session import Recorder

    def run(memory):
        llm = ScriptedLLM([f"```verilog\n{GOOD}\n```"])
        rec = Recorder(tmp_path / "t.jsonl")
        row = run_single(llm, task, RTLEnv(task, with_synth=False), rec, memory=memory)
        rec.close()
        return llm.seen[0][0]["content"], row

    base, _ = run(None)
    p = tmp_path / "m.json"
    FileMemory(p).add("declare outputs assigned in always blocks as reg")
    before = p.read_bytes()
    with_mem, row = run(FileMemory(p, frozen=True))
    assert "declare outputs assigned in always blocks as reg" in with_mem
    assert "Lessons from previous tasks" in with_mem and "Lessons" not in base
    assert with_mem.endswith(base[len(task.spec.strip()):])  # 经验只插在规格后面，指令部分不变
    assert row["result"] is not None and p.read_bytes() == before
    # 空经验文件 → 与基线逐字相同
    empty, _ = run(FileMemory(tmp_path / "none.json", frozen=True))
    assert empty == base
