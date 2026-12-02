"""分级奖励：语法/接口 → 功能对拍 → PPA。

设计要点：
- 功能分默认是二值的（全过才给），避免模型学会"只对一部分样本"的投机；partial_func_weight 留作消融开关。
- PPA 只在功能全过时计入，且与参考实现相对比较，封顶 1，避免为了面积牺牲正确性。
- 非法引用（偷看 testbench）直接给负分。
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import PPA, FailureType, StepResult


@dataclass
class RewardConfig:
    compile_weight: float = 0.1
    func_weight: float = 0.6
    ppa_weight: float = 0.3
    partial_func_weight: float = 0.0   # >0 时按不匹配率给部分分
    illegal_penalty: float = -1.0


def ppa_score(ppa: PPA, ref: PPA) -> float:
    area = min(1.0, ref.cells / ppa.cells) if ppa.cells > 0 else 1.0
    depth = min(1.0, ref.depth / ppa.depth) if ppa.depth > 0 else 1.0
    return 0.5 * area + 0.5 * depth


def compute_reward(res: StepResult, cfg: RewardConfig) -> float:
    f = res.failure
    if f == FailureType.ILLEGAL_REF:
        return cfg.illegal_penalty
    if f in (FailureType.SYNTAX_ERROR, FailureType.INTERFACE_MISMATCH, FailureType.ELAB_ERROR):
        return 0.0
    r = cfg.compile_weight
    if f in (FailureType.SIM_TIMEOUT, FailureType.FUNC_MISMATCH):
        # 部分分只给真正跑完的对拍；仿真提前结束时样本是残缺的，不能按比例给分
        if cfg.partial_func_weight and f == FailureType.FUNC_MISMATCH and res.samples:
            r += cfg.partial_func_weight * (1 - (res.mismatches or 0) / res.samples)
        return r
    r += cfg.func_weight
    if res.ppa and res.ref_ppa:
        r += cfg.ppa_weight * ppa_score(res.ppa, res.ref_ppa)
    return r
