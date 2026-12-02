# rtlagent

面向 **RTL 生成与自动验证** 的垂直领域 agent：给定自然语言规格，agent 自己编写 SystemVerilog，
用 lint、自写 testbench 仿真、查看波形、综合等手段迭代调试，最后提交给隐藏 testbench 判分。

项目有两条主线：

1. **一个做过对抗测试、可以当 RL 奖励的判分环境**（`rtlagent.env`）。统一的 `step(code)` 接口，返回分层失败归因
   （语法 / 接口 / 功能 / 综合）和分级奖励（编译 → 对拍 → PPA）。用 1672 个自动生成的错误实现反向验证过，
   没有一个被放过（[环境可信度](#环境可信度)）。
2. **一份统计上站得住的 single vs agent 结论**（[结果](#结果)）。同一批题、同一个模型，对比单次生成（不思考 / 思考）和 agent，
   报每题 token、按题 bootstrap 的 95% 置信区间；也记录了试过但没起作用的东西（[试过但没用的](#试过但没用的)）。

数据集：VerilogEval v2 spec-to-rtl，155 题（Prob099 数据集自身有 bug，已排除）。模型：`qwen3.8-flash`（阿里云百炼）。

- 设计文档：[docs/design.md](docs/design.md)
- 开发日志（每条：现象 → 原因 → 改动 → 教训）：[docs/devlog.md](docs/devlog.md)
- 新人上手：[docs/onboarding.md](docs/onboarding.md)

## 环境可信度

做 RL 的奖励函数，环境误判比模型差更危险，所以先证明判分器两个方向都可信：**正确答案不被误杀，错误答案不被放过**。
检出数字可以用 `uv run python scripts/mutation_test.py`（约 1 分钟，离线）生成 `runs/mutation_test`，再用 `uv run python scripts/report.py trust` 重算；注意带 `--tasks` 的子集运行会覆盖这个文件。

| 检查 | 结果 | 怎么复现 |
|---|---|---|
| 参考实现自检（正确答案不被误杀） | 155/155 通过（排除数据集 bug 题 Prob099） | `scripts/check_env.py -j 4` |
| 变异测试（错误答案不被放过） | 1672 个错误实现，检出 1663，**环境漏洞 0 个**；漏检的 9 个全部逐个核实为等价变异 | `scripts/mutation_test.py`（退出码 0） |
| 奖励性质 | 每题参考实现的 reward 最高；被检出的变异 reward ≤ 0.1；同一份代码判两次结果完全相同 | 同上 |
| 吞吐 | 单次 `step()`（含综合，8 进程并发）机器空闲时 p50 约 0.3 秒、p95 约 1.2 秒（devlog #21）；耗时随机器负载变化，机器忙时 `report.py trust` 会给出更大的值（一次实测 p50 0.77s、p95 6.7s） | `scripts/report.py trust` |
| 修复的判分漏洞 | 4 个会改变判分结论的：iverilog `sorry` 警告被当成错误（误杀 3 题）、DUT 里 `$finish` 提前结束仿真、DUT 自己打印伪造的结果行、DUT 读文件拿到随机 tag 后伪造带 tag 的结果行 | devlog #10、#18、#28 |
| 历史结果复核 | #18 修复后对 16 个运行、462 个样本只读扫描；#28 修复后对 372 个提交文件只读扫描。两次都没有一个样本的判分会因此改变 | devlog #18、#28 |

**针对“被评测的代码和判分器在同一个仿真进程里”的防护**（#18 + #28）：
静态检查拦 `$finish*` / `$stop` / `$fatal` / `$exit`、`tb.xxx` 引用、文件 / 系统 I/O（`$f*` / `$readmem*` / `$writemem*` / `$system`）和 `` `include ``，
并在 `iverilog -E` 预处理后的文本上再查一遍（宏拼接 `` `define END(x) $``x `` 藏不住被禁的名字）；
动态检查要求 0 不匹配时的样本数和参考实现自己对拍时完全一致（提前结束仿真会被拦下）；
官方 testbench 的 `Mismatches:` 行每次加随机 tag，只认带 tag 的行，且带 tag 的结果行必须恰好一行（多一行说明 DUT 伪造了结果，判非法）。
**这些都是黑名单，只堵住已知的作弊路径；根本解法（对综合后的网表仿真，构造上杜绝 I/O）见 devlog #28，是单独的里程碑。**

变异测试按预期的那一关逐类核对了拦截原因，覆盖 10 类：

| 变异 | 总数 | 检出 |
|---|---|---|
| allx / empty / finish_macro / tb_ref | 各 155 | 100% |
| invert | 242 | 100% |
| flip | 242 | 241 |
| delay | 103 | 102 |
| const0 / const1 | 各 155 | 152 / 154 |
| forged_line | 155 | 152 |

**已知盲区**（不是环境漏洞，是数据集 testbench 自身的问题，做 RL 提示集时要排除或标注，devlog #21）：
Prob053 的激励在第一个时钟沿前没给输入赋值，100 个样本只查 1 个，几乎是白送的奖励；Prob095、Prob136 上电不复位，有一段不检查；
Prob034、Prob053、Prob104 规格没写寄存器初值，不写初值的正确设计会被误杀。

## 结果

所有数字：同一个模型 `qwen3.8-flash`，agent 实验一律关闭思考（`RTLAGENT_ENABLE_THINKING=0`），单次生成分“不思考”“思考”两组。
调用失败的样本一律补跑，不排除（排除会高估通过率，devlog #9：补跑后失败的 20 题通过率 55%，其余 85%）。

### 全量 155 题，单次生成（n=1）

`uv run python scripts/report.py runs single_nothink single_full`

| 运行 | pass@1 | 95% CI（按题 bootstrap） | 输出 token/题 |
|---|---|---|---|
| `single_nothink` | 67.7%（105/155） | [60.0%, 74.8%] | 671 |
| `single_full`（思考） | 83.2%（129/155） | [77.4%, 89.0%] | 3,782 |

配对差 −15.5 个百分点，95% CI [−23.2, −7.7]，思考的单次生成显著更好：`uv run python scripts/report.py main single_nothink single_full`。

### 主结果：同一批新抽 30 题，single vs agent（M1，devlog #22）

30 题按 `single_nothink` 的全集失败比例分层抽取（10 道它失败、20 道它通过，`--seed 2`，排除调参用过的题），预注册在 devlog；
单次生成不思考 n=3、思考 n=2，agent（v4，不思考）n=2，**0 个 API 失败样本**，不追加题量、不换种子。

```bash
uv run python scripts/report.py main main_single_nothink main_single_full main_agent_v4 m2b_agent_spec_think_n2 --svg docs/img/main.svg
```

| 运行 | pass@1 | 95% CI（按题 bootstrap） | 每题 token（prompt + 输出） |
|---|---|---|---|
| `main_single_nothink`（n=3） | 75.6%（68/90） | [61.1%, 88.9%] | 约 0.9k |
| `main_single_full`（思考，n=2） | 91.7%（55/60） | [85.0%, 98.3%] | 约 5.4k |
| `main_agent_v4`（n=2） | 85.0%（51/60） | [73.3%, 95.0%] | 约 105.7k（prompt 101.6k） |
| `m2b_agent_spec_think_n2`（agent + 读规格那一轮开思考，n=2，见下） | 91.7%（55/60） | [81.7%, 100%] | 约 102.0k（prompt 94.7k） |

![pass@1 vs tokens per task](docs/img/main.svg)

按题配对差（A − B，每题通过率的均值差，95% CI 为按题 bootstrap，符号检验 p）：

| A − B | 差 | 95% CI | p |
|---|---|---|---|
| single 不思考 − single 思考 | −16.1pp | [−29.4, −3.9] 不跨 0 | 0.039 |
| single 不思考 − agent v4 | −9.4pp | [−24.4, +5.0] 跨 0 | 0.58 |
| single 思考 − agent v4 | +6.7pp | [−3.3, +16.7] 跨 0 | 0.45 |

**读法**：三个预注册对比里只有“思考 > 不思考”分得出来；agent v4 相对不思考单次点估计 +9.4pp、相对思考单次 −6.7pp，CI 都跨 0，位置分不出，
而 token 是单次思考的约 20 倍。agent 的收益来自不思考单次失败的题（Prob095/129/131/058 等），但它也改坏了单次稳定通过的 4 题（Prob043/079/118/128），
并且最难的题花得最多（Prob141/153/154 每样本 27 万～37 万 prompt token）且仍失败。
去掉 M0 标注的问题题 Prob095/153/031 后方向不变（`--drop Prob095 Prob153 Prob031`：75.6→80.2%、91.7→92.6%、85.0→87.0%）。
口径提醒：抽题按 `single_nothink` 的 n=1 结果分层，它的 75.6% 含回归均值效应，**不能当作它在全集的 pass@1（全集是 67.7%）**，只能看三者的相对位置。

### 更早的同批 30 题对比（探索性，n=1，只看方向）

devlog #19。两个留出集共 30 题，按 `single_nothink` 的结果抽取（20 道它失败、10 道它通过）：

| 方法 | 通过 | 每题 token |
|---|---|---|
| `single_nothink` | 10/30 | 输出约 1.1k |
| agent v4（`agent_v4_heldout` + `_heldout2`） | 18/30 | prompt 约 11.3 万、输出约 5.4k |
| `single_full` | **21/30** | 输出约 7.5k |

agent v4 比不思考的单次好，但**不如思考的单次**，而每题 token 约是后者的 15 倍；v4 对 single_full 独赢 3 题、被独赢 6 题，
McNemar 精确检验 p≈0.5，分不出差距。注意这 30 题是按 single_nothink 的失败比例“偏难地”抽的，所以不能当全集通过率。

### M2：错误经验库（负结果）与只在读规格那一轮开思考（候选正结果）

两个实验都在 M1 的同一批 30 题上、以 M1 的运行为配对基线，闸门和判读在跑之前写进 devlog。

**M2a 错误经验库（devlog #23，负结果，D4 到此为止）**：10 条通用经验（学习集是 M1 之外的 40 个失败样本，评测时冻结），注入不思考的单次生成。
`m2a_single_mem` 74.4%（67/90）vs 基线 75.6%，**−1.1pp，95% CI [−16.7, +14.4]，p=1.0**，闸门（CI 下界 > 0）没过，没有接进 agent。
经验确实压低了它针对的语法错误（16→11），但功能不符从 6 升到 12，只是把错误从一类挪到另一类。

**M2b 只在读规格那一轮开思考（devlog #24、#25）**：agent 的第 1 轮（写 `spec_trace.md`）开思考，其余轮次关闭，只加这一个开关（`eval --spec-thinking`）。

| 运行 | pass@1 | prompt/样本 | 输出/样本 |
|---|---|---|---|
| `main_agent_v4`（n=2） | 85.0%（51/60） | 101,617 | 4,124 |
| `m2b_agent_spec_think`（n=1，闸门） | 93.3%（28/30） | 89,422 | 7,216 |
| `m2b_agent_spec_think_n2`（n=2，两次合并） | 91.7%（55/60） | 94,727 | 7,236 |

配对差（M2b − `main_agent_v4`）：n=1 时 +8.3pp（CI [+1.7, +15.0]，p=0.062，过了 ≥ +6.7pp 的闸门）；扩到 n=2 后 **+6.7pp，95% CI [+1.7, +13.3]，符号检验 p=0.125**，
M2b 独赢 4 题、基线独赢 0 题、26 题持平。去掉 Prob095/153/031：+7.4pp，CI [+1.9, +14.8]。
**限制**：只有 4 题在贡献，而且全是基线本来一过一不过（1/2）的题，p 不显著，所以只能说“有提升的候选结论”，不能说“显著”；
它没有解决最难的 Prob141/153；总 token 和基线持平（输出多约 75%、prompt 少约 7%）；对思考的单次生成（91.7%）只是持平，**不能说 agent 超过了思考单次**。
n=1 的 +8.3pp 复核后降到 +6.7pp，说明单样本闸门会高估。

## 试过但没用的

这些都做过实验，代码没有保留，结论和证据在 devlog。正文里的数字都由 `scripts/report.py runs <运行名>` 重算。

| 想法 | 结果 | 为什么没用 |
|---|---|---|
| 测试先行 prompt（v3） | 开发集 3/8 → 6/8（`agent_v3b_p0`），但每题 prompt token 翻倍到 189k，5 个样本跑满 30 轮 | 瓶颈被推到“写对 testbench”，v4 修了 testbench 的具体失败模式，回到 7/8（`agent_v4_p0`）。开发集是调 prompt 用的，不算证据（#13～#14） |
| 换成没见过的题检验 v4 | 留出集 9/15，和 v2 逐题完全相同（`agent_v2_heldout` vs `agent_v4_heldout`） | 开发集上的提升没有迁移；剩下的错误是对规格的误读，v4 把“嘈杂的失败”变成了“干净但错误的通过”（#15） |
| v5：testbench 里加规格示例的字面期望值 | 留出集 2：9/15 vs 9/15（`agent_v4_heldout2` vs `agent_v5_heldout2`），修好 1、改坏 1 | 在诊断挑出来的题上验证，等于在训练集上测试（#15） |
| 让第二个模型只看规格独立写参考模型，交卷前对拍 | 30 题 18/30 → 19/30，prompt token +28% | 参考模型自己只有 15/30 正确，和 agent 一样准；检查者必须比被检查者更准。换成开思考的参考模型上限也只有约 +3/30（#16） |
| 注入 10 条通用错误经验（M2a） | 30 题 n=3：75.6% → 74.4%（−1.1pp，CI [−16.7, +14.4]） | 语法错误少了但功能错误多了，错误只是换了类型；加长 prompt 对已经会写的题是干扰（#23） |

教训：agent 的瓶颈是**写出可信的验证**，上限由**读懂规格**决定，而不是验证流程；评测要和最强的便宜基线（思考的单次生成）比，
不是只和 agent 自己的前一个版本比。

## 快速开始

依赖：Python ≥ 3.10、[uv](https://github.com/astral-sh/uv)、iverilog、verilator、yosys；sv2v 可选（没有时退回轻量改写，见 devlog #6）。

```bash
# Ubuntu
sudo apt-get install -y iverilog verilator yosys
# sv2v: https://github.com/zachjs/sv2v/releases

uv sync
./scripts/fetch_verilog_eval.sh          # 下载 VerilogEval v2（MIT），固定到 commit c498220
cp .env.example .env                     # 填入 DASHSCOPE_API_KEY
uv run rtlagent doctor                   # 检查环境
uv run pytest -q                         # 离线测试（不调用 LLM）
uv run python scripts/check_env.py       # 环境自检：参考实现应全部通过
uv run python scripts/mutation_test.py   # 反向自检：错误版本应全部判错（只有等价变异会漏检）
```

或者用 Docker：

```bash
docker build -t rtlagent .
docker run --rm -e DASHSCOPE_API_KEY=sk-xxx rtlagent uv run rtlagent eval --mode single --tasks Prob030 Prob045 --name smoke
```

## 使用

```bash
# 用 agent 解一道题（轨迹和工作目录保存在 runs/ 下）
uv run rtlagent solve Prob030

# 全量单次生成 baseline（155 题；不思考加 RTLAGENT_ENABLE_THINKING=0）
RTLAGENT_ENABLE_THINKING=0 uv run rtlagent eval --mode single --name single_nothink -j 4

# 抽一批题跑 agent：失败题 10 道 + 通过题 20 道，按种子随机抽（不要用 --limit：它取排序后的前 N 道，偏向编号小的题，devlog #15）
RTLAGENT_ENABLE_THINKING=0 uv run rtlagent eval --mode agent -n 2 -j 2 --name agent_exp1 \
    --failed-from single_nothink --n-failed 10 --passed-from single_nothink --n-passed 20 --seed 2

# 调用失败的样本补跑（不要排除）
uv run rtlagent eval --mode agent --name agent_exp1 --resume -j 2

# 汇总、逐题对比、逐轮看轨迹
uv run python scripts/analyze_run.py agent_exp1
uv run python scripts/compare_runs.py single_nothink agent_exp1
uv run python scripts/show_traj.py agent_exp1 Prob045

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

接 TRL / GRPO（`rtlagent.env.trl_reward`，devlog #27）：数据集要有 `prompt` 和 `task_id` 两列，奖励函数直接传给 `GRPOTrainer`。

```python
from rtlagent.env.trl_reward import reward_fn          # reward_fn(completions, task_id, **kw) -> list[float]
GRPOTrainer(model=..., reward_funcs=reward_fn, train_dataset=ds)
```

```bash
# 导出 SFT 轨迹（只含隐藏测试通过、以 submit 结束的 agent 轨迹，已去掉判分信息）、RL 提示集、失败样本集；评测集的题用 --exclude-tasks-from 排除
uv run python scripts/export_traj.py --runs agent_v4_p0 main_agent_v4 --exclude-tasks-from main_agent_v4 main_single_nothink
# 验证奖励函数和判分一致、组内方差、一组 8 个的耗时（离线）
uv run python scripts/validate_reward.py -j 8
# GRPO 冒烟（需要另装 torch / trl，见脚本开头；本机 Apple MPS 约 16 分钟）
uv run --with torch --with trl --with transformers --with datasets --with accelerate python scripts/grpo_smoke.py --steps 10
```

## 数字来源

README 里的每个数字对应一个运行名和一条可以重算的命令（运行结果在 `runs/`，不进 git；`runs/*/results.jsonl` 里是每个样本的原始判分）。

| README 里的数字 | 运行 / 数据 | 重算 |
|---|---|---|
| 155/155、1672 / 1663 / 9、奖励性质、step 耗时 | `runs/mutation_test`（`check_env.py` 不落盘，现场跑） | `scripts/check_env.py -j 4`、`scripts/mutation_test.py`、`scripts/report.py trust` |
| 单次生成 67.7% / 83.2% 及 CI | `single_nothink`、`single_full` | `scripts/report.py runs single_nothink single_full` |
| 补跑失败的 20 题 55% | `single_full`（补跑前后见 devlog #9） | devlog #9、`analyze_run.py` |
| 开发集 3/8、4/8、6/8、7/8 及 token | `agent_v2_p0`、`agent_v3a_p0`、`agent_v3b_p0`、`agent_v4_p0` | `scripts/report.py runs <运行名>` |
| 留出集 9/15（`agent_v2_heldout`、`agent_v4_heldout`、`agent_v4_heldout2`、`agent_v5_heldout2`）、10/15（`agent_v4cc_heldout2`）及 token | 同左 | 同上；逐题成对比较 `scripts/compare_runs.py A B` |
| 同批 30 题 10 / 18 / 21、独赢 3 / 6 题、p≈0.5 | `single_nothink`、`agent_v4_heldout`+`_heldout2`、`single_full` 的这 30 题 | `scripts/report.py main single_nothink single_full agent_v4_heldout+agent_v4_heldout2`（符号检验 p=0.508，等价于 3 vs 6 个不一致题的 McNemar 精确检验） |
| M1 主结果表、配对差、图 | `main_single_nothink`、`main_single_full`、`main_agent_v4` | `scripts/report.py main main_single_nothink main_single_full main_agent_v4 m2b_agent_spec_think_n2 --svg docs/img/main.svg`（逐对 CI 与 `scripts/paired_stats.py` 一致） |
| 奖励函数和判分一致：600/600 真实样本（single 480 + agent 提交 120）、1832/1832 变异体；同配置 3 个样本里 reward 有差异 7/30；一组 8 个 0.2–0.9 秒 | `runs/m3_reward_validation/report.json`（读 `single_*`、`main_*`、`m2b_*` 运行） | `scripts/validate_reward.py -j 8`（耗时随机器负载变，两次测量 0.2–0.9 秒） |
| 可做 SFT 的 agent 轨迹只有 6 条（4 题）；RL 提示集 92 题；失败样本 33 条 | `runs/m3_export/manifest.json` | `scripts/export_traj.py --runs ... --exclude-tasks-from agent_v4_heldout agent_v4_heldout2 main_agent_v4 main_single_nothink`（完整参数见 devlog #27） |
| GRPO 冒烟 10 步（Qwen2.5-Coder-0.5B，lr 1e-6）：链路跑通、0 次判分失败、reward 无可见上升 | `runs/m3_grpo_smoke/log_history.json` | `scripts/grpo_smoke.py --steps 10`（需另装依赖，约 16 分钟） |
| M2a −1.1pp | `main_single_nothink`、`m2a_single_mem` | `scripts/report.py main main_single_nothink m2a_single_mem` |
| M2b +8.3pp（n=1）、+6.7pp（n=2） | `main_agent_v4`、`m2b_agent_spec_think`、`m2b_agent_spec_think_b`、`m2b_agent_spec_think_n2`（前两个 n=1 运行拼成） | `scripts/report.py main main_agent_v4 m2b_agent_spec_think`、`... m2b_agent_spec_think_n2`；去掉问题题加 `--drop Prob095 Prob153 Prob031` |

## 结论的边界

数字都是在上面口径下的结果，不要外推：开发集 7/8 是调 prompt 用的题，不算证据；留出集 9/15 和 v2 逐题相同；“agent 超过基线”只在对
“按它的失败题抽样的不思考单次”成立，对思考的单次不成立；错误经验库只能写成“做过并如实报告了负结果”；读规格那一轮开思考只能写 +6.7pp（CI [+1.7, +13.3]，4 题贡献，p=0.125），不能写“显著”；GRPO 只做过 10 步冒烟（链路跑通，reward 没有可见上升，不能写“训练有提升 / 泛化”）；可训练的 agent 轨迹只有 6 条，不能写“用轨迹做了 SFT”。
