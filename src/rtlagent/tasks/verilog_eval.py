"""VerilogEval v2 (spec-to-rtl) 题目加载。

每道题三个文件：*_prompt.txt (规格)、*_ref.sv (RefModule 参考实现)、*_test.sv (testbench, 顶层 tb)。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# 数据集本身有问题的题目：参考实现与 testbench 端口不一致，任何答案都无法通过
KNOWN_BROKEN = {
    "Prob099_m2014_q6c": "RefModule ports Y1/Y3 but testbench connects Y2/Y4",
}

DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "data" / "verilog-eval" / "dataset_spec-to-rtl"


@dataclass(frozen=True)
class Task:
    id: str
    spec: str
    ref_path: Path
    test_path: Path
    top: str = "TopModule"
    ref_top: str = "RefModule"
    tb_top: str = "tb"


def load_tasks(
    root: Path | str | None = None,
    ids: list[str] | None = None,
    limit: int | None = None,
    include_broken: bool = False,
) -> list[Task]:
    root = Path(root) if root else DEFAULT_ROOT
    if not root.exists():
        raise FileNotFoundError(f"{root} not found; run scripts/fetch_verilog_eval.sh first")
    tasks = []
    for prompt in sorted(root.glob("*_prompt.txt")):
        tid = prompt.name.removesuffix("_prompt.txt")
        if tid in KNOWN_BROKEN and not include_broken:
            continue
        if ids and not any(tid == i or tid.startswith(i + "_") for i in ids):
            continue
        tasks.append(Task(tid, prompt.read_text(), root / f"{tid}_ref.sv", root / f"{tid}_test.sv"))
    return tasks[:limit] if limit else tasks
