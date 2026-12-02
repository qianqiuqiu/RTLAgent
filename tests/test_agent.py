from rtlagent.agent import Agent, AgentConfig
from rtlagent.env import FailureType
from rtlagent.session.recorder import Recorder, load

from .conftest import ScriptedLLM, needs_data, needs_eda
from .test_tools import GOOD, TB

pytestmark = [needs_eda, needs_data]


def test_full_episode_debug_then_submit(tmp_path, task):
    buggy = GOOD.replace("q <= d", "q <= ~d")
    llm = ScriptedLLM(
        [
            [("write_file", {"path": "TopModule.sv", "content": buggy}), ("write_file", {"path": "tb.sv", "content": TB})],
            [("lint", {})],
            [("simulate", {"files": ["TopModule.sv", "tb.sv"]})],
            [("inspect_wave", {"signals": ["d", "q"], "start": 0, "end": 30})],
            [("edit_file", {"path": "TopModule.sv", "old": "~d", "new": "d"})],
            [("simulate", {"files": ["TopModule.sv", "tb.sv"]})],
            [("submit", {}), ("lint", {})],  # submit 之后的调用应被跳过
        ]
    )
    rec = Recorder(tmp_path / "traj.jsonl")
    res = Agent(llm).run(task, tmp_path / "ws", recorder=rec)
    rec.close()

    assert res.stop_reason == "submitted"
    assert res.result.failure == FailureType.NONE
    assert res.turns == 7
    # 第 3 次仿真结果里能看到 bug
    sim_out = [m for m in llm.seen[3] if m["role"] == "tool"][-1]["content"]
    assert "MISMATCH" in sim_out
    # 每个 tool_call 都有对应的 tool 消息（OpenAI 协议要求）
    events = load(tmp_path / "traj.jsonl")
    msgs = [e["message"] for e in events if e["event"] == "message"]
    call_ids = [c["id"] for m in msgs if m["role"] == "assistant" for c in m.get("tool_calls", [])]
    tool_ids = [m["tool_call_id"] for m in msgs if m["role"] == "tool"]
    assert call_ids == tool_ids
    assert events[-1]["event"] == "end"


def test_nudge_then_give_up_then_auto_submit(tmp_path, task):
    llm = ScriptedLLM([[("write_file", {"path": "TopModule.sv", "content": GOOD})], "I think it's done.", "ok", "bye"])
    res = Agent(llm, cfg=AgentConfig(max_no_tool_nudges=2)).run(task, tmp_path / "ws")
    assert res.stop_reason == "auto_submitted"
    assert res.result.functional_pass


def test_llm_error_is_captured(tmp_path, task):
    class Boom(ScriptedLLM):
        def chat(self, messages, tools=None):
            raise ConnectionError("network down")

    res = Agent(Boom([])).run(task, tmp_path / "ws")
    assert res.stop_reason == "error" and "network down" in res.error


def test_exhaustion_submits_last_verified_design(tmp_path, task):
    """复现 Prob045 的失败模式：自测通过后又把设计改坏，轮数耗尽。应提交通过自测的快照。"""
    broken = GOOD.replace("q <= d", "q <= ~d")
    llm = ScriptedLLM(
        [
            [("write_file", {"path": "TopModule.sv", "content": GOOD}), ("write_file", {"path": "tb.sv", "content": TB})],
            [("simulate", {"files": ["TopModule.sv", "tb.sv"]})],          # 通过 -> 快照
            [("write_file", {"path": "TopModule.sv", "content": broken})],  # 改坏
            [("lint", {})],
        ]
    )
    res = Agent(llm, cfg=AgentConfig(max_turns=4, budget_warning_turns=0)).run(task, tmp_path / "ws")
    assert res.stop_reason == "auto_submitted_verified"
    assert res.result.functional_pass
    sim_out = [m for m in llm.seen[2] if m["role"] == "tool"][-1]["content"]
    assert "ALL CHECKS PASSED" in sim_out


def test_budget_warning_is_sent_once(tmp_path, task):
    llm = ScriptedLLM([[("list_files", {})]] * 6)
    Agent(llm, cfg=AgentConfig(max_turns=6, budget_warning_turns=3)).run(task, tmp_path / "ws")
    warnings = [m for m in llm.seen[-1] if m["role"] == "user" and "turns left" in m["content"]]
    assert len(warnings) == 1 and "3 turns left" in warnings[0]["content"]


def test_budget_warning_survives_a_turn_without_tool_calls(tmp_path, task):
    """回归测试：剩余轮数恰好等于阈值的那一轮模型没调工具（走了 nudge 分支），之后也要补发提醒。"""
    tool = [("list_files", {})]
    llm = ScriptedLLM([tool] * 4 + ["thinking out loud"] + [tool] * 3)  # 第 5 轮后剩 3 轮，正好是阈值
    Agent(llm, cfg=AgentConfig(max_turns=8, budget_warning_turns=3)).run(task, tmp_path / "ws")
    warned = lambda view: [m for m in view if m["role"] == "user" and "turns left" in m["content"]]  # noqa: E731
    assert len(warned(llm.seen[6])) == 1 and "2 turns left" in warned(llm.seen[6])[0]["content"]  # 第 6 轮之后补发
    assert len(warned(llm.seen[-1])) == 1


def test_graded_code_is_saved_for_regrade(tmp_path, task):
    """自动提交快照时，被判分的是快照而不是最新文件；submitted.sv 必须是快照，regrade 才能复现。"""
    from rtlagent.evaluate import _submitted_code

    broken = GOOD.replace("q <= d", "q <= ~d")
    llm = ScriptedLLM(
        [
            [("write_file", {"path": "TopModule.sv", "content": GOOD}), ("write_file", {"path": "tb.sv", "content": TB})],
            [("simulate", {"files": ["TopModule.sv", "tb.sv"]})],
            [("write_file", {"path": "TopModule.sv", "content": broken})],
        ]
    )
    out = tmp_path / "run"
    ws = out / "workspaces" / f"{task.id}__s0"
    rec = Recorder(out / "trajectories" / f"{task.id}__s0.jsonl")
    res = Agent(llm, cfg=AgentConfig(max_turns=3, budget_warning_turns=0)).run(task, ws, recorder=rec)
    rec.close()
    assert res.stop_reason == "auto_submitted_verified"
    assert (ws / "submitted.sv").read_text() == GOOD and (ws / "TopModule.sv").read_text() == broken
    assert _submitted_code(out, {"task_id": task.id, "sample": 0, "mode": "agent"}) == GOOD


def test_spec_turn_thinking_only_on_first_turn(tmp_path, task):
    llm = ScriptedLLM([[("write_file", {"path": "spec_trace.md", "content": "x"})], [("write_file", {"path": "TopModule.sv", "content": GOOD})], [("submit", {})]])
    Agent(llm, cfg=AgentConfig(spec_turn_thinking=True)).run(task, tmp_path / "ws")
    assert llm.extra_bodies == [{"enable_thinking": True}, None, None]


def test_spec_turn_thinking_off_by_default(tmp_path, task):
    llm = ScriptedLLM([[("write_file", {"path": "TopModule.sv", "content": GOOD})], [("submit", {})]])
    Agent(llm).run(task, tmp_path / "ws")
    assert llm.extra_bodies == [None, None]
