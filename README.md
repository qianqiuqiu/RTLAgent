# rtlagent

面向 **RTL 生成与自动验证** 的垂直领域 agent：给定自然语言规格，agent 自己编写 SystemVerilog，
用 lint、自写 testbench 仿真、查看波形、综合等手段迭代调试，最后提交给隐藏 testbench 判分。

执行环境 `rtlagent.env` 同时也是后续 RL 后训练的环境：统一的 `step(code)` 接口，
返回分层失败归因（语法 / 接口 / 功能 / 综合）和分级奖励（编译 → 对拍 → PPA）。

- 设计文档：[docs/design.md](docs/design.md)
- 开发日志：[docs/devlog.md](docs/devlog.md)
- 交接文档（当前进展与下一步）：[HANDOFF.md](HANDOFF.md)

## 快速开始

依赖：Python ≥ 3.10、[uv](https://github.com/astral-sh/uv)、iverilog、verilator、yosys；sv2v 可选（没有时退回轻量改写，见 devlog #6）。

```bash
# Ubuntu
sudo apt-get install -y iverilog verilator yosys
# sv2v: https://github.com/zachjs/sv2v/releases

uv sync
./scripts/fetch_verilog_eval.sh          # 下载 VerilogEval v2（MIT）
cp .env.example .env                     # 填入 DASHSCOPE_API_KEY
uv run rtlagent doctor                   # 检查环境
uv run pytest -q                         # 离线测试（不调用 LLM）
uv run python scripts/check_env.py       # 环境自检：参考实现应全部通过
uv run python scripts/mutation_test.py   # 反向自检：错误版本应全部判错（只有等价变异会漏检）
```

或者用 Docker：

```bash
docker build -t rtlagent .
docker run --rm -e DASHSCOPE_API_KEY=sk-xxx rtlagent uv run rtlagent eval --mode single --limit 10
```

## 使用

```bash
# 用 agent 解一道题（轨迹和工作目录保存在 runs/ 下）
uv run rtlagent solve Prob030

# 单次生成 baseline
uv run rtlagent eval --mode single --limit 20 --name single_qwen

# agent 评测，每题 3 个样本，统计 pass@1 / pass@3
uv run rtlagent eval --mode agent --limit 20 -n 3 --name agent_qwen

# 切换模型 / 切到本地 vLLM 部署的后训练模型
uv run rtlagent eval --model qwen-plus ...
uv run rtlagent eval --base-url http://localhost:8000/v1 --model my-rtl-grpo ...
```

在 `.env` 里设置 `RTLAGENT_PRICE_IN` / `RTLAGENT_PRICE_OUT`（元/百万 token，以百炼控制台为准）后，
`summary.json` 会包含花费。

## 直接使用环境（RL / 评测）

```python
from rtlagent.tasks import load_tasks
from rtlagent.env import RTLEnv

task = load_tasks(ids=["Prob030"])[0]
env = RTLEnv(task)
res = env.step(generated_code)
res.failure   # FailureType.FUNC_MISMATCH ...
res.reward    # 0.1
res.output_hints, res.ppa, res.diagnostics
```
