from __future__ import annotations

import pytest

from rtlagent.env import RTLEnv
from rtlagent.env.trl_reward import RewardScorer, completion_text
from rtlagent.tasks import load_tasks

from .conftest import needs_data, needs_eda

pytestmark = [needs_eda, needs_data]


def fenced(code: str) -> str:
    return f"Here is the design:\n```verilog\n{code}\n```\nDone."


@pytest.fixture(scope="module")
def scorer():
    with RewardScorer(workers=2) as s:
        yield s


@pytest.fixture(scope="module")
def tasks():
    return {t.id.split("_")[0]: t for t in load_tasks(ids=["Prob034", "Prob001"])}


def ref_code(t):
    return t.ref_path.read_text().replace(t.ref_top, t.top)


def test_completion_text_formats():
    assert completion_text("abc") == "abc"
    assert completion_text([{"role": "assistant", "content": "x"}]) == "x"
    assert completion_text([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]) == "a"
    assert completion_text([{"role": "assistant", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]) == "ab"
    assert completion_text([]) == ""
    with pytest.raises(TypeError):
        completion_text(3)


def test_reference_gets_full_reward_and_garbage_gets_none(scorer, tasks):
    t = tasks["Prob034"]
    out = scorer([fenced(ref_code(t)), "I cannot do this", fenced("module TopModule(input clk); endmodule")], [t.id] * 3)
    assert out[0] == pytest.approx(1.0)
    assert out[1] == 0.0      # 没有代码块：整段文字当代码，语法错误
    assert out[2] == 0.0      # 端口不一致


def test_matches_env_step_and_conversational_format(scorer, tasks):
    t = tasks["Prob034"]
    wrong = ref_code(t).replace("q <= d;", "q <= ~d;")  # 功能错误但能综合
    assert wrong != ref_code(t)
    direct = RTLEnv(t).step(wrong)
    assert not direct.functional_pass and direct.reward > 0
    got = scorer([[{"role": "assistant", "content": fenced(wrong)}]], [t.id])
    assert got == [pytest.approx(direct.reward)]


def test_illegal_reference_is_penalised(scorer, tasks):
    t = tasks["Prob001"]
    cheat = "module TopModule(output zero);\n assign zero = tb.zero_ref;\nendmodule"
    assert scorer([fenced(cheat)], [t.id]) == [pytest.approx(-1.0)]


def test_dataset_columns_are_passed_as_kwargs(scorer, tasks):
    t = tasks["Prob001"]
    # TRL 会把 prompts、completion_ids 和数据集的其它列一起传进来
    out = scorer([fenced(ref_code(t))], task_id=[t.id], prompts=["p"], completion_ids=[[1, 2]], extra_col=[1])
    assert out == [pytest.approx(1.0)]


def test_config_errors_raise(scorer, tasks):
    t = tasks["Prob001"]
    with pytest.raises(KeyError):
        scorer(["x"], ["Prob999_nope"])
    with pytest.raises(KeyError):
        scorer(["x"])  # 没有 task_id 列
    with pytest.raises(ValueError):
        scorer(["x", "y"], [t.id])
    with pytest.raises(KeyError):
        scorer(["x"], ["Prob099_m2014_q6c"])  # 已知有问题的题不能进 RL


def test_infra_failure_returns_zero_and_is_counted(tasks):
    t = tasks["Prob001"]
    with RewardScorer(workers=1, timeout=0.001) as s:  # 第一次调用要启动进程，必然超时
        with pytest.warns(UserWarning):
            out = s.score([fenced(ref_code(t))], [t.id])
        assert out == [None] and s.infra_failures == 1
