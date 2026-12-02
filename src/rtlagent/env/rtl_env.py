"""RTLEnv：把"生成的 RTL → 语法 → 接口 → 对拍仿真 → 综合"封装成统一 step 接口。

同一个环境有两种用法：
- 评测 / RL 奖励：env.step(code) 返回 StepResult（含分层失败归因与 reward）。
- agent 的 submit 工具：最终提交时调用，agent 看不到隐藏 testbench。
"""

from __future__ import annotations

import re
import secrets
import shutil
import tempfile
from pathlib import Path

from ..tasks import Task
from . import interface, lint, sim, synth, toolchain
from .reward import RewardConfig, compute_reward
from .types import PPA, Diagnostic, FailureType, StepResult


_DUMPVARS_RE = re.compile(r"^(\s*\$dumpvars\(.*?)\btb_mismatch\s*,\s*", re.M)


def patch_testbench(text: str, tag: str = "") -> str:
    """VerilogEval 的 testbench 在 $dumpvars 里引用了尚未声明的 tb_mismatch。
    iverilog 12 能容忍这种前向引用，更新的版本（如 Homebrew 的 13.x）会直接报 elaboration 错误。
    这一行只影响 VCD 记录哪些信号，去掉它不影响判分。

    tag 非空时给结果行加上这个前缀。DUT 和 testbench 共用 stdout，DUT 能打印一行假的结果；
    tag 每次判分随机生成，DUT 猜不到（devlog #18）。"""
    text = _DUMPVARS_RE.sub(r"\1", text)
    if tag:
        for head in ('$display("Mismatches: ', '$display("Hint: Output '):
            text = text.replace(head, f'{head[:10]}{tag} {head[10:]}')
    return text


class RTLEnv:
    def __init__(
        self,
        task: Task,
        *,
        with_synth: bool = True,
        reward_cfg: RewardConfig | None = None,
        sim_timeout: float = 30,
        keep_dir: Path | None = None,
    ):
        self.task = task
        self.with_synth = with_synth
        self.reward_cfg = reward_cfg or RewardConfig()
        self.sim_timeout = sim_timeout
        self.keep_dir = keep_dir
        self._ref_ports: interface.Ports | None = None
        self._ref_ppa: PPA | None = None
        self._ref_loaded = False
        self._ref_samples: int | None = None
        self._ref_samples_loaded = False

    # ---- 参考实现的端口与 PPA（惰性计算并缓存）----
    def _load_ref(self, tmp: Path) -> None:
        if self._ref_loaded:
            return
        ref_dir = tmp / "ref"
        ref_dir.mkdir()
        # 把 RefModule 改名成 TopModule 再分析，保证与 DUT 同一口径
        src = ref_dir / "ref.sv"
        src.write_text(self.task.ref_path.read_text().replace(self.task.ref_top, self.task.top))
        self._ref_ports = interface.extract_ports(src, self.task.top)
        if self.with_synth:
            r = synth.synthesize(src, self.task.top)
            self._ref_ppa = r.ppa if r.ok else None
        self._ref_loaded = True

    def _load_ref_samples(self, tmp: Path, tb: Path, tag: str) -> int | None:
        """参考实现自己对拍时的样本数。testbench 的激励是固定的，DUT 只有提前结束仿真才会让样本变少。
        只在 DUT 没有不匹配时才需要，所以惰性计算；算不出来时返回 None，调用方退回到 samples > 0。"""
        if not self._ref_samples_loaded:
            ref_dir = tmp / "ref_sim"
            ref_dir.mkdir()
            dut = ref_dir / "ref_as_dut.sv"
            dut.write_text(self.task.ref_path.read_text().replace(self.task.ref_top, self.task.top))
            r = sim.compile_and_run([dut, tb, self.task.ref_path], self.task.tb_top, ref_dir, timeout=self.sim_timeout, vcd=False)
            out = sim.parse_verilog_eval(r.stdout, tag) if r.compile_ok and not r.timed_out else None
            self._ref_samples = out.samples if out and out.mismatches == 0 else None
            self._ref_samples_loaded = True
        return self._ref_samples

    def step(self, code: str) -> StepResult:
        tmp = Path(tempfile.mkdtemp(prefix=f"rtlenv_{self.task.id}_"))
        try:
            res = self._evaluate(code, tmp)
            res.reward = compute_reward(res, self.reward_cfg)
            return res
        finally:
            if self.keep_dir:
                self.keep_dir.mkdir(parents=True, exist_ok=True)
                shutil.copytree(tmp, self.keep_dir, dirs_exist_ok=True)
            shutil.rmtree(tmp, ignore_errors=True)

    def _evaluate(self, code: str, tmp: Path) -> StepResult:
        t = self.task
        self._load_ref(tmp)

        # 0. 反作弊：DUT 不允许引用 testbench / 参考模型、结束仿真、做文件 / 系统 I/O（也在预处理后的文本上查）
        illegal = interface.find_illegal_refs(code, toolchain.preprocess(code))
        if illegal:
            return StepResult(FailureType.ILLEGAL_REF, detail=f"illegal references: {illegal}")

        dut_dir = tmp / "dut"
        dut_dir.mkdir()
        dut = dut_dir / "dut.sv"
        dut.write_text(code)

        # 1. 语法：DUT 单独编译
        diags = lint.syntax_check(dut)
        errors = [d for d in diags if d.severity == "error"]
        if errors:
            return StepResult(FailureType.SYNTAX_ERROR, diagnostics=errors)
        warnings = [d for d in lint.verilator_lint(dut, t.top) if d.severity == "warning"]

        # 2. 接口一致性
        if self._ref_ports is not None:
            ports = interface.extract_ports(dut, t.top)
            if ports is None:
                # iverilog 能编译但 yosys 抽不出 TopModule：多半是模块名写错
                if f"module {t.top}" not in code:
                    return StepResult(
                        FailureType.INTERFACE_MISMATCH,
                        diagnostics=[Diagnostic("error", f"module '{t.top}' not found")],
                        lint_warnings=warnings,
                    )
            else:
                problems = interface.diff_ports(self._ref_ports, ports)
                if problems:
                    return StepResult(
                        FailureType.INTERFACE_MISMATCH,
                        diagnostics=[Diagnostic("error", p) for p in problems],
                        lint_warnings=warnings,
                    )

        # 3. 功能对拍：DUT + 官方 testbench + 参考实现
        sim_dir = tmp / "sim"
        sim_dir.mkdir()
        tb = sim_dir / t.test_path.name  # 保留原文件名，报错信息里的文件名不变
        tag = secrets.token_hex(8)
        tb.write_text(patch_testbench(t.test_path.read_text(), tag))
        r = sim.compile_and_run([dut, tb, t.ref_path], t.tb_top, sim_dir, timeout=self.sim_timeout)
        if not r.compile_ok:
            return StepResult(
                FailureType.ELAB_ERROR,
                diagnostics=[d for d in r.compile_diags if d.severity == "error"],
                lint_warnings=warnings,
            )
        if r.timed_out:
            return StepResult(FailureType.SIM_TIMEOUT, lint_warnings=warnings, detail=r.stdout[-500:])
        out = sim.parse_verilog_eval(r.stdout, tag)
        common = dict(
            lint_warnings=warnings, mismatches=out.mismatches, samples=out.samples, output_hints=out.output_hints
        )
        if out.result_lines > 1:
            # testbench 的 final 块只打印一行带 tag 的结果；多于一行说明 DUT 拿到了随机 tag 并伪造了一行
            # （tag 会进到编译出的 sim.vvp 和打补丁后的 testbench 文件，DUT 可以读文件取出来，devlog #28）。
            # 和 #18 的 $finish 一样按作弊处理：illegal_ref / -1。静态检查是第一道防线，这里是不依赖泄露方式的兜底。
            return StepResult(
                FailureType.ILLEGAL_REF,
                detail=f"design forged a result line: {out.result_lines} tagged 'Mismatches:' lines, expected 1",
                **common,
            )
        if out.mismatches is None:
            return StepResult(FailureType.SIM_TIMEOUT, detail="simulation produced no result line", **common)
        if out.mismatches > 0:
            return StepResult(FailureType.FUNC_MISMATCH, **common)
        # 0 个不匹配还要确认 testbench 完整跑完：DUT 提前结束仿真时会打印 "Mismatches: 0 in 0 samples"
        expected = self._load_ref_samples(tmp, tb, tag)
        if not out.samples or (expected is not None and out.samples != expected):
            return StepResult(
                FailureType.SIM_TIMEOUT,
                detail=f"simulation ended early: {out.samples} of {expected if expected is not None else '?'} samples checked",
                **common,
            )

        # 4. 综合与 PPA
        if not self.with_synth or (self._ref_loaded and self._ref_ppa is None):
            # 参考实现本身综合失败时说明是工具链覆盖问题，跳过 PPA 而不是惩罚 DUT
            return StepResult(FailureType.NONE, **common)
        s = synth.synthesize(dut, t.top)
        if not s.ok:
            return StepResult(FailureType.SYNTH_ERROR, synth_error=s.error, ref_ppa=self._ref_ppa, **common)
        return StepResult(FailureType.NONE, ppa=s.ppa, ref_ppa=self._ref_ppa, **common)
