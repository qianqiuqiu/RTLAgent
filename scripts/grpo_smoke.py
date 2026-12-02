"""GRPO 冒烟测试：小模型 + TRL GRPOTrainer + rtlagent.env.trl_reward.reward_fn，跑几步，证明闭环能转。

只用来证明“生成 → 判分 → 优势 → 反传”这条链路通，几十步的 reward 曲线不能说明泛化。
依赖不在项目的 pyproject 里（太重），用 uv 临时带上：

  uv run --with torch --with trl --with transformers --with datasets --with accelerate \\
      python scripts/grpo_smoke.py --steps 10

默认配置是在 20GB 的 MPS 上能跑通的（每步 1 个提示 × 8 个样本、最长 384 token、lr 1e-6）：每步 2 个提示 + 768 token 会在第 3 步
显存不足；lr 1e-5 第一步之后模型退化成不停输出（生成长度涨到上限，reward 归 0）。
数据来自 export_traj.py 的输出（rl_prompts.jsonl 已排除评测集和 M0 标注的问题题）；
任务挑 rl_task_stats.json 里通过过的题里规格最短的 N 道，小模型才有机会拿到非零奖励。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def pick_tasks(export_dir: Path, n: int) -> list[dict]:
    prompts = [json.loads(ln) for ln in (export_dir / "rl_prompts.jsonl").read_text().splitlines() if ln.strip()]
    stats = json.loads((export_dir / "rl_task_stats.json").read_text())
    easy = [p for p in prompts if stats.get(p["task_id"], {}).get("pass_rate", 0) > 0]
    easy.sort(key=lambda p: (len(p["prompt"][0]["content"]), p["task_id"]))
    return easy[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--export-dir", default="runs/m3_export")
    ap.add_argument("--out", default="runs/m3_grpo_smoke")
    ap.add_argument("--tasks", type=int, default=20)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--group", type=int, default=8, help="每个提示生成几个样本")
    ap.add_argument("--prompts-per-step", type=int, default=1)
    ap.add_argument("--max-completion", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from rtlagent.env.trl_reward import RewardScorer

    rows = pick_tasks(Path(a.export_dir), a.tasks)
    print(f"{len(rows)} tasks: {[r['task_id'] for r in rows]}")
    ds = Dataset.from_list(rows)  # 列: task_id, prompt（对话格式）

    scorer = RewardScorer(workers=4)

    def reward_fn(completions, task_id, **kw):  # 包一层只为了让 TRL 日志里的名字固定
        return scorer(completions, task_id)

    cfg = GRPOConfig(
        output_dir=a.out,
        max_steps=a.steps,
        num_generations=a.group,
        per_device_train_batch_size=a.group * a.prompts_per_step,
        max_completion_length=a.max_completion,
        learning_rate=a.lr,
        temperature=1.0,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=a.seed,
        bf16=False,
        use_cpu=not (torch.cuda.is_available() or torch.backends.mps.is_available()),
        log_completions=False,
    )
    # 自己先在 CPU 上加载再交给 trainer：transformers 5.x 的多线程权重加载在 trl 里直接往 MPS 拷贝时会卡死 / 段错误
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    trainer = GRPOTrainer(model=model, processing_class=tokenizer, reward_funcs=reward_fn, args=cfg, train_dataset=ds)
    trainer.train()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = [h for h in trainer.state.log_history if "reward" in h]
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1, default=str))
    print("\nstep  reward_mean  reward_std  frac_zero_std")
    for h in log:
        print(f"{h.get('step'):>4}  {h['reward']:.3f}        {h.get('reward_std', float('nan')):.3f}       {h.get('frac_reward_zero_std', float('nan'))}")
    print(f"infra failures in reward scoring: {scorer.infra_failures}")
    scorer.close()


if __name__ == "__main__":
    main()
