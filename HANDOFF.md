# 交接文档（给在本地持续运行的 agent）

> 你在用户的 Mac 上工作，可以自己跑命令、读输出、改代码、提交。用户不会再把输出复制给你。
> 先读完这份文档，再读 `docs/design.md`（架构）和 `docs/devlog.md`（踩过的坑，共 17 条，开头有一段“主线”，**一定要读**）。

## 1. 项目是什么

`rtlagent`：面向 RTL 生成与自动验证的垂直领域 agent，是用户简历上的 agent 项目。
输入自然语言规格，agent 写 SystemVerilog，自己 lint、写 testbench 仿真、看波形、综合，最后提交给**隐藏 testbench** 判分。

执行环境 `src/rtlagent/env/`（`RTLEnv.step(code)` → 分层失败归因 + 分级奖励）之后会被用户的后训练项目
（GRPO / TRL）直接复用，**环境的正确性优先级最高**。

数据集：VerilogEval v2 spec-to-rtl，155 题（Prob099 数据集自身有 bug，已排除）。

## 2. 本地环境（已配好，不要改）

- `.env`：`DASHSCOPE_API_KEY`、`RTLAGENT_BASE_URL`（阿里云百炼业务空间专属地址，免费额度）、
  `RTLAGENT_MODEL=qwen3.8-flash`。**不要打印、提交或修改 key。**
- 模型默认开启思考。agent 实验一律关闭思考：命令前加 `RTLAGENT_ENABLE_THINKING=0`。
- EDA：Homebrew 的 iverilog（比 12 新，testbench 已自动打补丁）、verilator、yosys；**没有 sv2v**（已有兜底，正常）。
- 每次会话开始先跑：
  ```bash
  git pull
  uv run rtlagent doctor            # 最后一行要是 ping: OK
  uv run pytest -q                  # 当前 40 个测试全过
  ```

## 3. 当前结果（截至交接时）

| 运行名 | 配置 | 结果 | 每题 token |
|---|---|---|---|
| `single_full` | 单次生成 + 思考，155 题（已 regrade） | **pass@1 = 83.2%**（129/155） | 输出 3782 |
| `single_nothink` | 单次生成，不思考，155 题 | **pass@1 = 67.7%**（105/155） | 输出 671 |
| `agent_try` | agent v1，不思考，single_nothink 失败题的前 3 道 | 1/3 | prompt 72.7k |
| `agent_v2` | agent v2（快照、预算提醒、testbench 时序规范、折叠旧版本） | 1/3 | prompt 41.5k（**-43%**） |
| `agent_v4_p0` | agent v4，P0 开发集 4 题 × 2 | **7/8**（v2 同批 3/8） | prompt 113k |
| `agent_v4_heldout` / `_heldout2` | agent v4，两个留出集各 15 题 | 9/15、9/15（v2 / v5 成对比较也都是 9/15；v5 代码已删） | prompt 约 110k |
| `agent_v4cc_heldout` / `_heldout2` | v4 + 独立参考模型对拍（已放弃，代码已删） | 9/15、10/15 | prompt 约 145k |
| 同一批 30 道留出题 | single_nothink / agent v4 / single_full | 10/30、18/30、**21/30**（devlog #19） | — |

2026-10-02 这一轮的细节见 devlog 开头的“主线”、#13～#17 和末尾的“本轮小结”。当前代码里的 agent 就是 v4。

agent 的 3 道题：Prob034_dff8、Prob039_always_if、Prob045_edgedetect2。**3 道题只能看方向，不能下结论。**

single_nothink 的 50 道失败题：24 个 syntax_error（其中 12 个是 `output` 没声明成 `reg` 就在 always 里赋值）、
25 个 func_mismatch、1 个 interface_mismatch。另有 1 个 synth_error 功能已通过，算在 105 道通过题里。语法类 agent 用 lint 能修（Prob039 已验证）。

## 4. 工作规则（必须遵守）

1. **不泄露评测答案**。不要把 `*_ref.sv`、`*_test.sv` 的内容，或某道题的隐藏判分结果，写进 prompt、记忆或任何 agent 可见的地方。
   不要加针对某一道题的提示。改进必须是通用的 RTL / 验证知识。
2. **改了 `src/rtlagent/env/` 后必须跑**：`uv run pytest -q` 和 `uv run python scripts/check_env.py -j 4`（要求 155/155 none），
   然后对已有运行跑 `uv run rtlagent regrade <run>`，不需要重新调用模型。
3. **实验口径**：一次运行里不要混用开/关思考、不同模型或不同代码版本。每次改动用新的 `--name`（如 `agent_exp1`），
   并用 `scripts/compare_runs.py` 和之前的运行逐题对比。
4. **调用失败要补跑**，不要排除（devlog #9）：`uv run rtlagent eval ... --name <同名> --resume -j 2`。
5. **控制成本**（免费额度有限）：agent（v4）现在大约每题 11 万 prompt token。先用 3～5 道题验证想法，确认方向后再扩大。
   单次运行超过 30 道题之前，先在 devlog 里写清楚目的和预计 token 数。
6. **记录**：每个有意义的发现都按现有格式追加到 `docs/devlog.md`（现象 → 原因 → 改动 → 教训），这是用户面试的素材。
7. **提交**：在分支 `claude/affectionate-sagan-iqen9b` 上提交并 push，小步提交，提交信息说清楚改了什么、为什么。
   `runs/`、`.env`、`data/verilog-eval/` 都在 `.gitignore` 里，不要强行加入。

## 5. 标准迭代流程

```bash
# 1) 小规模跑一次
RTLAGENT_ENABLE_THINKING=0 uv run rtlagent eval --mode agent --tasks Prob045 Prob066 Prob078 --name agent_exp1 -j 2
# 2) 看汇总和逐题对比
uv run python scripts/analyze_run.py agent_exp1
uv run python scripts/compare_runs.py agent_v4_p0 agent_exp1
# 3) 逐轮看失败的轨迹，找卡点
uv run python scripts/show_traj.py agent_exp1 Prob045          # 加 --full 看工具输出全文
# 4) 改代码 → 写回归测试（tests/conftest.py 里有 ScriptedLLM，可以离线复现失败模式）→ pytest
# 5) 用新的 --name 重跑同一批题，对比；方向对了再扩大题量
```

工作目录：`runs/<name>/workspaces/<task>__s0/` 里有 agent 最终的 `TopModule.sv`、`tb.sv`，可以直接用 iverilog 复现。

## 6. 下一步（按优先级）

### P0：自测“自我确认”——agent 改 testbench 去迎合错误的设计
**状态（2026-10-02）：告一段落。** “改期望值迎合设计”已由测试先行消除（devlog #13～#14），但留出集通过率没变：
剩下的是设计和测试共享同一遍对规格的误读（#15）。下面三个办法都试过了，第三个（独立参考模型）没有带来真实修复，
代码已删除（#16）。建议转向 P2，或者只在“读规格”这一步开思考。
以下是原始描述。

**最重要的发现。** Prob045 规格写的是 “set to 1 **the cycle after** the transition”，即输出应该是寄存器输出、晚一拍。
agent 两次都写成了组合逻辑（早一拍）。testbench 报不匹配时，agent 判断“testbench 错了”，就把**期望值改成和设计一致**。
设计和测试由同一个模型、基于同一个误解写出来，“自测通过”就不能说明设计是对的。
（v2 的第 9 轮：“The waveform shows the DUT is correct ... My testbench model was wrong”。）

可以尝试的通用改法（逐个做、逐个对比）：
- **先规格后设计**：写设计之前，让 agent 根据规格写出一张逐周期的期望时序表
  （例如“第 N 拍 in 变化 → 第 N+1 拍 anyedge 为 1”），testbench 的期望值必须从这张表推出来。
- **修改 testbench 期望值时必须引用规格原文**，说明为什么原来的期望错了；不能因为“和设计不一致”就改。
- 可选：一个专门的工具或子步骤，只看规格、不看设计，独立生成 testbench 的参考模型，避免和设计共享误解。

验证用的题（同类时序问题）：Prob045_edgedetect2、Prob066_edgecapture、Prob078_dualedge、Prob063_review2015_shiftcount。
注意：这些题的选择只是用来观察，不要把它们的具体内容写进 prompt。

### P1：扩大评测，验证 agent（v4）是否真的有效
- 在 single_nothink 的 50 道失败题里取 20 道跑 agent，并**另取 10 道 single 已通过的题**，检查 agent 会不会把对的改错。
  已有参数：`--failed-from RUN --n-failed N --passed-from RUN --n-passed M --seed S --exclude 前缀...`。
  2026-10-02 已在两个留出集（各 10 道失败题 + 5 道通过题）上跑过 v4，见 devlog #15。
- 最终要拿到“同一批题上 single_nothink vs agent”的对比，以及“agent（不思考） vs single_full（思考）”的参照。

### P2：D4 记忆（错误经验库）
- 必须**先划分题目**：一部分题用来积累经验（可以利用隐藏测试的反馈），另一部分题只用来评测。不能用同一批题既学又测。
- 典型可以沉淀的经验：寄存器没有复位时给确定的初值（Prob034/053/104 都是在时间 5 有 1 个不匹配，见 devlog #2）、
  `output` 要声明成 `reg` / `logic` 才能在 always 里赋值、枚举赋值需要显式转换。
- 接口已经留好：`src/rtlagent/memory/base.py`（`recall` / `record`）。

### P3：上下文管理收尾（D3）
- 已有：旧工具输出折叠（`--no-elide` 关闭）、旧版本代码折叠（`--no-fold` 关闭）。
- 做消融：同一批题分别跑默认 / `--no-fold` / `--no-elide`，量 prompt token 和通过率。
- 超预算时的 LLM 摘要 compaction 还没做，优先级低于上面几项。

### P4：D6/D7
- 把轨迹导出为 SFT / RL 训练格式（轨迹里保存的是**未折叠**的完整历史）。
- README 补结果表和一张对比图。

## 7. 已知的坑（详见 devlog）

- iverilog 的 `sorry:` 在返回码为 0 时只是警告（#10，已修）。
- DUT 提前结束仿真会让隐藏 testbench 打印 `Mismatches: 0 in 0 samples`（#18，已修：禁止 `$finish` 等、要求样本数和参考实现一致、结果行加随机前缀防伪造）。
- testbench 自带的 TIMEOUT 不算失败，以 `Mismatches:` 行为准，和官方脚本不同（#1c）。
- 思考模式下 `max_tokens` 似乎不限制思考长度，难题一次能输出 3 万多 token（#9）。
- 排除调用失败的题会让通过率偏高，因为失败和难度相关（#9）。
- agent 的瓶颈是“写出可信的验证”，不是“写设计”（#11 + 上面 P0）。

## 8. 用户回来时

在 devlog 末尾写一段“本轮小结”：做了什么、关键数字（附运行名，方便复查）、还没解决的问题、建议的下一步。
