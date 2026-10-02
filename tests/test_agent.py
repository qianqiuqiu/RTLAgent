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


SPEC_MODEL_REPLY = (
    "q is registered (posedge clk).\n```verilog\nmodule TopModule(input clk, input [7:0] d, output reg [7:0] q);\n"
    "  initial q = 8'h0;\n  always @(posedge clk) q <= d;\nendmodule\n```"
)


def test_cross_check_pauses_submit_once_on_disagreement(tmp_path, task):
    """独立参考模型（devlog #17）：第一次提交和规格模型不一致 -> 暂停并给反例；同一份代码再交 -> 放行。"""
    buggy = GOOD.replace("q <= d", "q <= ~d")
    llm = ScriptedLLM(
        [
            SPEC_MODEL_REPLY,  # 独立读者：只看规格，写 SpecModel（照抄了 TopModule 名字，应被改名）
            [("write_file", {"path": "TopModule.sv", "content": buggy})],
            [("submit", {})],
            [("submit", {})],
        ]
    )
    rec = Recorder(tmp_path / "traj.jsonl")
    res = Agent(llm, cfg=AgentConfig(cross_check=True)).run(task, tmp_path / "ws", recorder=rec)
    rec.close()
    paused = [m for m in llm.seen[3] if m["role"] == "tool"][-1]["content"]
    assert "Submission paused" in paused and "DIFF" in paused and "spec model: q=" in paused
    assert res.stop_reason == "submitted" and not res.result.functional_pass
    assert res.info["spec_model"] == "ok" and res.info["spec_model_pass"] is True
    assert [c["status"] for c in res.info["cross_checks"]] == ["disagree"]
    # 独立读者的调用不进 agent 的消息历史
    assert all("reference model, not a design" not in str(m.get("content")) for m in llm.seen[1])
    events = load(tmp_path / "traj.jsonl")
    assert any(e["event"] == "spec_model" and "module SpecModel" in e["code"] for e in events)


def test_cross_check_agreement_submits_directly(tmp_path, task):
    llm = ScriptedLLM([SPEC_MODEL_REPLY, [("write_file", {"path": "TopModule.sv", "content": GOOD})], [("submit", {})]])
    res = Agent(llm, cfg=AgentConfig(cross_check=True)).run(task, tmp_path / "ws")
    assert res.stop_reason == "submitted" and res.result.functional_pass and res.turns == 2
    assert [c["status"] for c in res.info["cross_checks"]] == ["agree"]


def test_cross_check_skips_unusable_model(tmp_path, task):
    llm = ScriptedLLM(["I cannot write that.", [("write_file", {"path": "TopModule.sv", "content": GOOD})], [("submit", {})]])
    res = Agent(llm, cfg=AgentConfig(cross_check=True)).run(task, tmp_path / "ws")
    assert res.stop_reason == "submitted" and res.info["spec_model"] == "no_code"
    assert [c["status"] for c in res.info["cross_checks"]] == ["skipped"]


def test_spec_oracle_normalizes_outputs_and_repairs_once(task):
    from rtlagent.agent.crosscheck import SpecOracle

    # 不带 reg 的 output 在 always 里赋值：直接规范化，不需要修复轮
    plain = SPEC_MODEL_REPLY.replace("output reg [7:0] q", "output [7:0] q")
    o = SpecOracle.build(ScriptedLLM([plain]), task)
    assert o.status == "ok" and "output logic [7:0] q" in o.code and o.ports["q"] == ("output", 8)
    # 其它编译错误：带着报错修一次
    broken = SPEC_MODEL_REPLY.replace("q <= d;", "q <= d")
    llm = ScriptedLLM([broken, SPEC_MODEL_REPLY])
    o = SpecOracle.build(llm, task)
    assert o.status == "ok" and o.detail == "repaired x1" and "compile errors" in llm.seen[1][-1]["content"]
    o = SpecOracle.build(ScriptedLLM([broken, broken]), task)
    assert o.status == "bad_model" and "compile errors" in o.detail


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
