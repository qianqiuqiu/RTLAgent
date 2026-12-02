"""环境层的数据结构。agent 工具和后训练奖励共用这些类型。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


class FailureType(str, Enum):
    """分层失败归因。顺序即检查顺序，越靠前越"低级"。"""

    NONE = "none"                      # 功能全过且可综合
    ILLEGAL_REF = "illegal_ref"        # 引用了 testbench / 参考模型内部信号（reward hacking）
    SYNTAX_ERROR = "syntax_error"      # DUT 自身无法编译
    INTERFACE_MISMATCH = "interface_mismatch"  # 端口名/方向/位宽与规格不一致
    ELAB_ERROR = "elab_error"          # 与 testbench 一起编译失败（其它 elaboration 问题）
    SIM_TIMEOUT = "sim_timeout"        # 仿真没有完整跑完：超时（组合环、死循环等）、没有结果行、样本数少于参考实现
    FUNC_MISMATCH = "func_mismatch"    # 功能对拍不一致
    SYNTH_ERROR = "synth_error"        # 功能正确但不可综合


@dataclass
class Diagnostic:
    """一条结构化的编译/lint 诊断。"""

    severity: str          # "error" | "warning"
    message: str
    line: int | None = None
    code: str | None = None  # 例如 verilator 的 WIDTHEXPAND
    file: str | None = None

    def __str__(self) -> str:
        where = f"{self.file}:" if self.file else ""
        loc = f"{where}{self.line}: " if self.line else where
        tag = f"[{self.code}] " if self.code else ""
        return f"{self.severity}: {loc}{tag}{self.message}"


@dataclass
class PPA:
    """综合结果。面积用通用门数近似，延时用最长组合逻辑深度近似（无工艺库）。"""

    cells: int
    depth: int
    cell_breakdown: dict[str, int] = field(default_factory=dict)


@dataclass
class StepResult:
    failure: FailureType
    reward: float = 0.0
    diagnostics: list[Diagnostic] = field(default_factory=list)
    lint_warnings: list[Diagnostic] = field(default_factory=list)
    mismatches: int | None = None
    samples: int | None = None
    output_hints: dict[str, str] = field(default_factory=dict)  # 每个输出端口的不匹配摘要
    ppa: PPA | None = None
    ref_ppa: PPA | None = None
    synth_error: str | None = None
    detail: str = ""

    @property
    def functional_pass(self) -> bool:
        return self.failure in (FailureType.NONE, FailureType.SYNTH_ERROR)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["failure"] = self.failure.value
        d["functional_pass"] = self.functional_pass
        return d
