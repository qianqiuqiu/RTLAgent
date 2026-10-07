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
  uv run pytest -q                  # 当前 41 个测试全过
  ```

## 3. 当前结果（截至 2026-10-04）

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
2. **改了 `src/rtlagent/env/` 后必须跑**：`uv run pytest -q`、`uv run python scripts/check_env.py -j 4`（要求 155/155 none）
   和 `uv run python scripts/mutation_test.py`（退出码要是 0：漏检的正好是 devlog #21 那 9 个等价变异、奖励性质没问题、没有编译不过的变异），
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

## 6. 推进路线（2026-10-04 定，按顺序做）

**目标定位**：不再改 agent prompt。项目的主线是“一个做过对抗测试、可以当 RL 奖励的判分环境”加“一份统计上站得住的
single vs agent 结论”。AI4EDA 岗看前者，Agent 岗看后者的诊断和实验方法。

每完成一个里程碑：在这里把状态改成 ✅ 并写上 devlog 编号和运行名；结果写进 devlog（现象 → 原因 → 改动 → 教训）。

### M0 判分环境“不误放”验证 —— 离线，0 token —— ✅ 2026-10-04（devlog #21）
> 结果：1672 个变异、环境漏洞 0 个；9 个漏检全是等价变异；奖励性质全部成立；step p50 0.32s / p95 1.16s。
> 做 RL 提示集时要排除或标注：Prob053（只查 1/100 个样本）；Prob095、Prob136（上电不复位，一段不检查）；
> Prob034/053/104（规格没写初值，不写初值的正确设计会被误杀）。
- `scripts/mutation_test.py`：对 155 道题的参考实现自动生成错误版本（空模块、常数 0/1、输出取反、翻转一位、
  寄存器输出多延一拍、去掉 `initial`、宏拼出来的中途 `$finish`、自己打印假结果行、`tb.xxx` 引用），全部送进 `RTLEnv.step`。
- 输出每类变异的检出率；没检出的逐个归类为“等价变异”（例如那一位在激励下从不变化）或“环境漏洞”。
- 同一个脚本检查奖励性质：参考实现的 reward 是该题最高；被检出的变异 reward ≤ 0.1；同一份代码 step 两次结果相同；
  单次 step 耗时 P50/P95（决定以后 GRPO 的吞吐）。
- 发现漏洞就修，补回归测试，跑 pytest + `check_env.py`（155/155）。顺手把 `fetch_verilog_eval.sh` 固定到数据集 commit `c498220`。
- **完成标准**：每个没检出的变异都有归类，环境漏洞为 0（或已修复）。结果写 devlog #21。

### M1 统计上站得住的主结果 —— 付费，约 590 万 token（唯一必须花钱的一步）—— ✅ 2026-10-05（devlog #22）
> 结果（30 题，运行名 `main_single_nothink` n=3 / `main_single_full` n=2 / `main_agent_v4` n=2）：75.6% / 91.7% / 85.0%；
> 只有“思考 > 不思考”的 CI 不跨 0；agent 对两者的差都跨 0。agent 约 10 万 prompt token/样本，实际共 609.7 万。0 infra error。
- **抽题**：新抽 30 题，按全集的通过/失败比例分层（single_nothink 失败 50/155 ≈ 32% → 10 道失败 + 20 道通过），
  排除开发集 4 题和已用过的 30 道留出题：`--failed-from single_nothink --n-failed 10 --passed-from single_nothink --n-passed 20 --seed 2 --exclude ...`。
- **先预注册**：跑之前在 devlog 写假设、抽题命令、n、停止规则、预计 token。
- **三个运行**：`main_single_nothink`（-n 3）、`main_single_full`（-n 2）、`main_agent_v4`（-n 2，关思考）。
  token 估算：agent 失败题每题约 13.5 万、通过题约 7 万 → (10×135k + 20×69k)×2 ≈ 5.5M；两个 single 合计约 0.35M。
- **停止规则**：agent 跑完前 10 个样本，如果均值超过 15 万/样本，降到 n=1 并记录。
- `scripts/paired_stats.py`（约 50 行，不加新 flag）：每题通过率取样本均值，两两配对差做按题 bootstrap 的 95% 置信区间，
  加符号检验；报每题 token。
- **完成标准**：0 个 infra error（用 `--resume` 补跑，不排除）；三方两两差值都有置信区间。分不出差距也如实报告，不追加题量。

### M2 二选一的改进实验，以 M1 的 agent 为配对基线 —— 付费，有闸门
> M2a 闸门已跑（2026-10-06，devlog #23，运行 `m2a_single_mem`）：记忆 − 基线 = −1.1pp，CI [−16.7, +14.4]，闸门没过，D4 到此为止（不接 agent）。
> 代码保留：`FileMemory`、`eval --memory`、`lessons/lessons_v1.json`。
> M2b 闸门已跑（2026-10-07，devlog #24，运行 `m2b_agent_spec_think`，n=1）：93.3% vs 基线 85.0%，+8.3pp，CI [+1.7, +15.0]，p=0.062，过闸门；
> 已扩到 n=2（devlog #25，`m2b_agent_spec_think_n2` = `m2b_agent_spec_think` + `_b`）：91.7% vs 85.0%，+6.7pp，CI [+1.7, +13.3]，p=0.125，4 题贡献（079/118/128/154，全是基线 1/2 的题）；
> 141/153 仍失败。可以写成“有提升的候选结论”并如实带上 4 题和 p 值，不能写“显著”。M2 到此完成（M2a 负结果、M2b 候选正结果），不再扩大。代码：`eval --spec-thinking`。
- **M2a 错误经验库（D4）**，先做，便宜：
  - 学经验的题和评测的题严格分开：学习集用已有轨迹加 single_nothink 在非 M1 题上的失败样本；评测集就是 M1 的 30 题。
  - `FileMemory`：最多 10 条经验，全部注入，不做检索；`frozen=True` 时 `record` 不写。加测试保证评测时经验文件不变
    （`loop.py:180` 每题结束都会把带隐藏判分结果的 outcome 交给 `memory.record`，必须先有冻结模式）。
  - 用 grep 确认经验里没有题号和题目特有的信号名（规则 1）。
  - 闸门：single_nothink + 记忆在 M1 的 30 题上 -n 3（约 0.3M，含提炼），和 `main_single_nothink` 配对比较。
    置信区间不跨 0 才接进 agent（再加约 5.5M），否则写成负结果，D4 到此为止。
- **M2b 只在读规格那一轮开思考**：`LLMClient.chat()` 加一个 `extra_body` 参数，第 1 轮（写 `spec_trace.md`）开思考，其余关闭。
  只加这一个开关。闸门：M1 的 30 题 n=1（约 2.7M），点估计提升不到 +2/30 就停，写成负结果。
- 两个里最多只把一个扩大到 n=2。

### M3 打通 RL 闭环 —— 离线，0 API 额度
- `scripts/export_traj.py`：SFT 数据只取隐藏测试通过的 agent 轨迹（未折叠历史，OpenAI messages + tools 格式），
  **去掉 submit 结果里的 `data` 和一切隐藏判分信息**；RL 提示集（task_id + 规格）；失败样本集按类别统计。加测试断言输出里没有隐藏结果。
- `rtlagent/env/trl_reward.py`：`reward_fn(completions, task_id, **kw) -> list[float]`，抽代码块调 `RTLEnv.step`，进程池并行。
- 用已有单次生成样本加 M0 的变异验证：reward 和判分 100% 一致；同一题多个样本的 reward 有差异的比例（GRPO 需要组内方差）；
  一组 8 个样本要多少秒。
- 可选（有 GPU 才做）：Qwen2.5-Coder-0.5B + TRL `GRPOTrainer`，20 道简单题、每组 8 个、约 50 步，交付一条训练集 reward 曲线。
  只声称“闭环跑通”，不声称泛化。没有 GPU 就做 10 步冒烟测试。

### M4 README 和面试材料 —— 离线
- README：环境可信度表（155/155、M0 检出率、#18 三层防护）；M1 主结果表（含每题 token 和置信区间）；
  一张图（横轴每题 token 取对数，纵轴 pass@1，带误差棒）；“试过但没用的”（v3/v5 prompt、独立参考模型）；M2 的结果。
- 修 README 里用 `--limit` 选题的示例（有偏差）和 `.env.example` 的默认模型；更新 design.md 路线图状态。
- **完成标准**：README 里每个数字都能追溯到一个运行名，并能用 `scripts/` 下的脚本重算。

**预算**：推荐 M0 + M1 + M2a 闸门 + M2b n=1 + M3（不含 GRPO）+ M4 ≈ 890 万 token（不做 M2b ≈ 620 万）；上一轮约 1700 万。
M0、M3、M4 离线，可以和 M1 的运行并行。

**明确不做**：新的 prompt 版本和新的 CLI flag；上下文消融（每组约 550 万，价值低）；LLM compaction；全量 155 题跑 agent；
agent 每题 n≥3；换模型对比；独立参考模型、多 agent 互验、检索式记忆；PPA 精化或改奖励权重；为了显著追加题量或换种子重抽。

### 简历口径（数字都核实过，见 devlog #18～#21）
- 可以写：环境自检 155/155（排除 1 道数据集 bug 题）；修复 3 个会改变判分结论的漏洞（`sorry` 误判误杀 3 题、`$finish` 提前结束、
  伪造结果行），462 个历史样本复核无一受影响；排除调用失败会高估通过率（失败的 20 题补跑后 55%，其余 85%）；
  single 不思考 67.7%、思考 83.2%（155 题，n=1）；同批 30 题 agent 18/30 vs 思考单次 21/30，token 约 15 倍，差距不显著（McNemar p≈0.5）。
- 不能单独写：开发集 7/8（是调 prompt 用的题，且 2 个是 Prob078 竞争型通过）；留出集 9/15（和 v2 逐题相同）；
  token -43%（3 题，降幅全来自 1 题，另两题反而涨了）；“agent 超过基线”（只超过了按其失败题抽样的不思考单次）。
- 没做完之前不能写：用于 GRPO 训练、错误经验库、轨迹导出。

### 之前的 P0～P4（2026-10-02 之前的计划，状态）
- P0 自测“自我确认”：已解决“改期望值迎合设计”，但留出集通过率不变（devlog #13～#16），不再继续。
- P1 扩大评测：两个留出集已跑（#15）；同批对比见 #19；统计上站得住的版本并入 M1。
- P2 D4 记忆 → M2a。P3 上下文消融 → 不做。P4 D6/D7 → M3、M4。

## 7. 已知的坑（详见 devlog）

- iverilog 的 `sorry:` 在返回码为 0 时只是警告（#10，已修）。
- DUT 提前结束仿真会让隐藏 testbench 打印 `Mismatches: 0 in 0 samples`（#18，已修：禁止 `$finish` 等、要求样本数和参考实现一致、结果行加随机前缀防伪造）。
- testbench 自带的 TIMEOUT 不算失败，以 `Mismatches:` 行为准，和官方脚本不同（#1c）。
- 思考模式下 `max_tokens` 似乎不限制思考长度，难题一次能输出 3 万多 token（#9）。
- 排除调用失败的题会让通过率偏高，因为失败和难度相关（#9）。
- agent 的瓶颈是“写出可信的验证”，不是“写设计”（#11 + 上面 P0）。

## 8. 用户回来时

在 devlog 末尾写一段“本轮小结”：做了什么、关键数字（附运行名，方便复查）、还没解决的问题、建议的下一步。
