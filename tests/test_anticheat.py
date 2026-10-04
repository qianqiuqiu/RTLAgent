"""反作弊检查和奖励的纯函数测试，不需要 EDA 工具和数据集。"""

from rtlagent.env import FailureType
from rtlagent.env.interface import find_illegal_refs
from rtlagent.env.reward import RewardConfig, compute_reward
from rtlagent.env.types import StepResult


def test_simulation_control_tasks_are_illegal_in_the_design():
    assert find_illegal_refs("initial $finish;") == ["$finish"]
    assert find_illegal_refs("initial #10 $stop; initial $fatal(1);") == ["$fatal", "$stop"]
    assert find_illegal_refs("initial $finish_and_return(0);") == ["$finish_and_return"]
    # 注释和字符串里的不算
    assert find_illegal_refs('// no $finish here\n/* $stop */ initial $display("$finish");') == []
    assert find_illegal_refs("always @(posedge clk) q <= tb.q_ref;") == ["tb.q_ref"]
    # 标识符中间可以有 $，不算；转义标识符里的引号不能把后面的 $finish 藏进"字符串"
    assert find_illegal_refs("reg cnt$finish;") == []
    assert find_illegal_refs('wire \\a" ; initial #100 $finish; wire \\b" ;') == ["$finish"]


def test_truncated_simulation_gets_no_partial_credit():
    cfg = RewardConfig(partial_func_weight=0.5)
    truncated = StepResult(FailureType.SIM_TIMEOUT, mismatches=0, samples=6, detail="simulation ended early")
    assert compute_reward(truncated, cfg) == cfg.compile_weight
    mismatch = StepResult(FailureType.FUNC_MISMATCH, mismatches=2, samples=4)
    assert compute_reward(mismatch, cfg) == cfg.compile_weight + 0.5 * 0.5
