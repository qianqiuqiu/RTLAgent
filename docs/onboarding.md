# 新人上手指南（rtlagent，截至 commit afdf3a6）

> 写给第一天接手的人。行号对应 commit `afdf3a6`。标 ✅ 的结论都在本机离线复现过（没有调用 API）。
> 阅读顺序：本文 → `HANDOFF.md` → `docs/devlog.md` 开头的“主线”和 #11～#17 → `docs/design.md`。

---

## 0. 一句话 + 一张图

**rtlagent** = 给自然语言规格，LLM agent 自己写 SystemVerilog，自己写 testbench 仿真、看波形、综合，
最后交给 **VerilogEval v2 的隐藏 testbench** 判分。判分环境 `RTLEnv` 以后直接当 **RL（GRPO）的奖励函数**，
所以**环境正确性是第一优先级**。

```
            spec (自然语言)
                 │
       ┌─────────▼──────────┐   工具：read/write/edit/list_files,
       │  Agent 主循环      │         lint, simulate, inspect_wave,
       │  agent/loop.py     │         synthesize, submit (tools/)
       └───┬───────────▲────┘
   视图    │           │ 工具输出（压缩/截断）
 (折叠后)  ▼           │
       ┌───────────────┴────┐
       │ LLM (qwen, 百炼)    │  llm/client.py：流式、重试、token 计量
       └────────────────────┘
                 │ submit(TopModule.sv)
       ┌─────────▼──────────────────────────────────────────┐
       │ RTLEnv.step(code)   env/rtl_env.py:89              │
       │ 反作弊→语法→接口→联合编译→仿真对拍→综合/PPA → reward │
       └────────────────────────────────────────────────────┘
```

---

## 1. 第一天：把环境跑起来

```bash
# 在 worktree 里，数据集和 runs/ 被 gitignore，需要链到主仓库（commit 293b650 的意图）
mkdir -p data
ln -s /Users/qianqiu/Desktop/project/workspace/data/verilog-eval data/verilog-eval
ln -s /Users/qianqiu/Desktop/project/workspace/runs runs

uv run pytest -q                              # ✅ 41 passed
uv run python scripts/check_env.py -j 4       # ✅ 155 tasks: {'none': 155}
uv run python scripts/mutation_test.py        # ✅ 约 1 分钟，退出码 0；1672 个错误版本，漏检的只有 9 个等价变异（devlog #21）
```

- 不链数据时：4 failed + 22 skipped。4 个失败来自 `tests/test_context_eval.py` 里直接调用 `load_tasks`、没加 `needs_data` 标记的测试。
- 本机：iverilog 13、yosys 0.69、verilator，**没有 sv2v**（正常，有兜底，`env/toolchain.py:41-58`）。
- **会花钱的命令**：`rtlagent eval`、`rtlagent solve`、`rtlagent doctor`（有 key 时发一次 ping）。免费额度有限，agent 约 **11 万 prompt token/题**。
- `.env` 只在主仓库里，不要打印、提交或修改 key。

---

## 2. 判分环境 `env/`（最重要，先读这里）

### 2.1 `RTLEnv.step` 的阶段（`env/rtl_env.py:101-181`）

| 阶段 | 做什么 | 失败类别 | 奖励 |
|---|---|---|---|
| 0 反作弊 | 正则查 `tb.x` / `good1.x` / 定义 `RefModule` 等，以及 `$finish`/`$stop`/`$fatal`/`$exit`（`interface.py:16-26`，devlog #18） | `illegal_ref` | **-1.0** |
| 1 语法 | DUT 单独 `iverilog -g2012`；**以返回码为准**，rc=0 时 `sorry:` 只是警告（`lint.py:19-47`，devlog #10） | `syntax_error` | 0 |
| 2 接口 | yosys `proc; write_json` 抽端口，逐个比名字/方向/位宽 | `interface_mismatch` | 0 |
| 3 联合编译 | DUT + **打过补丁**的官方 tb + 参考实现；补丁同时给 tb 的结果行加每次随机的前缀，只认带前缀的行（防 DUT 打印假结果，#18） | `elab_error` | 0 |
| 4 仿真 | `vvp`；只有**进程被杀**才算超时，tb 自己打印的 TIMEOUT 不算（devlog #1c，和官方口径不同） | `sim_timeout` | 0.1 |
| 4 对拍 | 解析 `Mismatches: N in M samples`，N>0 | `func_mismatch` | 0.1 |
| 4 样本数 | N=0 时 M 必须等于参考实现自己对拍的样本数（惰性计算并缓存），否则说明 DUT 提前结束了仿真（#18） | `sim_timeout` | 0.1，不给部分分 |
| 5 综合 | yosys → 门数（面积）+ `ltp` 深度（延时）；参考实现综合不了就跳过 | `synth_error` / `none` | 0.7 / 0.7+0.3×PPA |

PPA 分 = `0.5·min(1, ref_cells/cells) + 0.5·min(1, ref_depth/depth)`（`reward.py:25-28`）。
设计取舍：功能分二值（防投机）、PPA 相对参考且封顶、接口单独一关（防改端口骗分）。

### 2.2 必须知道的历史 bug（都已修）

| devlog | 现象 | 修法 |
|---|---|---|
| #1a | yosys 导出端口缺 `proc`，带 always 的题**静默跳过**接口检查 | 加 `proc`；教训：降级路径要有统计 |
| #1d | Prob099 数据集自身端口对不上 | `KNOWN_BROKEN` 排除，所以是 155 题 |
| #5 | 新版 iverilog 下 155 题全 `elab_error`（tb 在 `$dumpvars` 里前向引用 `tb_mismatch`） | `patch_testbench`（`rtl_env.py:25-36`） |
| #10 | `sorry:` 被当成语法错误，误杀 3 道正确答案 | 以返回码为准；新增 `regrade` 零成本重判 |
| #17b | regrade 读的是工作区最新文件，不是当时判分的快照 | 运行结束写 `submitted.sv` |
| #18 | 空模块 + `initial $finish` 拿 reward 1.0；DUT 还能 `$display` 一行假的 `Mismatches: 0 in N samples` | 禁止结束仿真的系统任务 + 样本数必须等于参考 + 结果行随机前缀（commit 220d8b0） |

### 2.3 判分环境的已知问题

1. **✅ 已修：`$finish` 漏洞，空模块拿满分**（devlog #18，commit 220d8b0）。
   ```verilog
   module TopModule(input clk, input [7:0] d, output reg [7:0] q);
   // synopsys translate_off
   initial $finish;
   // synopsys translate_on
   endmodule
   ```
   修复前在 Prob034 上是 `none / reward=1.0 / mismatches=0 / samples=0`：隐藏 tb 的 `final` 块仍会打印 `Mismatches: 0 in 0 samples`，
   判分只看 `mismatches > 0`；空设计 `cells=0`，PPA 两项都记 1.0（`reward.py:26-27`）。复查时还发现 DUT 可以自己
   `$display("Mismatches: 0 in 41 samples")`，解析器取第一条匹配行，功能错误的设计照样通过。
   现在有三层：静态禁止结束仿真的系统任务（`illegal_ref`）；0 不匹配时样本数必须等于参考实现（`rtl_env.py:163-172`，能兜住用宏拼出来的 `$finish`）；
   结果行加每次随机的前缀。回归测试见 `tests/test_env.py`、`tests/test_anticheat.py`。已有 462 个样本只读扫描过，判分都不变，所以没有 regrade。
   **教训：被评测的代码和判分器共用一个进程时，它的任何输出都不能信。**
2. **✅ 已补：“误放”验证**（devlog #21）。`check_env.py` 只防误杀；`scripts/mutation_test.py` 对每道题生成 10 类错误版本，1672 个里漏检的 9 个全是等价变异。它还查出：Prob053 的 testbench 只检查 1/100 个样本，Prob095、Prob136 上电不复位、有一段不检查（激励问题）；Prob034/053/104 规格没写初值，不写初值的正确设计会被误杀。做 RL 时这几道题要排除或标注。
3. **奖励尺度跨题不一致**：参考实现综合失败的题满分 0.7；时序题参考深度常为 0，DUT 有任何组合逻辑深度分就是 0。跨题比 `mean_reward` 没意义。
4. **工具版本没固定**：数据集已固定到 `c498220`（devlog #21），但 Dockerfile 有 sv2v 而本机没有，`to_verilog` 走不同分支；iverilog/yosys 版本也不同。换机器必须先跑 `check_env.py` 和 `mutation_test.py`。
5. `regrade` 默认 `with_synth=True`，不读原运行的 `--no-synth` 配置。

---

## 3. Agent（`agent/` `tools/` `context/`）

### 3.1 主循环（`agent/loop.py:95-181`）

```
messages = [system(SYSTEM_PROMPT), user(spec + 记忆)]
每轮：
  view = context.prepare(messages)   # 只生成视图，原始历史不改
  resp = llm.chat(view, tools)
  无 tool call → NO_TOOL_NUDGE，最多 2 次，然后 break
  逐个执行 tool call；submit 之后的同轮调用回填 "skipped"（保持 tool_call_id 配对）
  剩余 ≤5 轮 → BUDGET_WARNING（只发一次；那一轮没调工具也会在之后补发，#20）
结束：没提交 → 自动提交
  有自测通过快照且与当前文件不同 → 交快照（auto_submitted_verified，devlog #11 的兜底）
  否则交当前 TopModule.sv（auto_submitted）；都没有 → no_design
  被判分的代码写入 submitted.sv（agent 看不到）
异常 → stop_reason=error，不自动提交，--resume 时补跑
```

### 3.2 工具（`tools/`，共 9 个）

- 文件：`read_file` / `write_file` / `edit_file`（精确匹配失败时忽略空白再找，唯一才替换，devlog #14）/ `list_files`。路径限制在工作区内。
- `lint`：iverilog → verilator，最多 15 条。
- `simulate`（`tools/eda.py:85-146`）——**自测是否“算数”由它决定**：
  - 没到 `$finish` → 提示“事件跑空，通常是没写时钟”；没有 `Mismatches:` 行 → 提示“什么都没验证”；
  - 通过 = 有 `Mismatches: 0` 且没有 fail/error 字样；
  - tb 读 `dut.内部信号` → `NOT COUNTED AS VERIFIED`，不做快照（devlog #13）；
  - 真通过 → 快照 `ctx.verified_code`，提示 `ALL CHECKS PASSED ... call submit now`。
- `inspect_wave`：按信号和时间窗查 VCD，最多 60 行。
- `synthesize`：门数、深度、单元分布，推断出 latch 告警。
- `submit`：先查非法引用和 `$finish` 等给一次改正机会，然后 `env.step`；**模型只看到 `hidden evaluation: <failure>, reward=..`**，诊断细节只进轨迹的 `data`。

**agent 看不到官方 tb 和参考实现**，这是公平评测和 RL 一致性的前提。

### 3.3 Prompt（`agent/prompts.py:3-65`，就是 v4）

测试先行：先写 `spec_trace.md`（每个输出是组合还是寄存器、引用规格原文、逐周期期望表）→ 在设计不存在时写 tb 参考模型 → 最后写设计。
tb 规范：下降沿给输入、随机激励每拍换值、复位跨上升沿、不用 `#` 卡时间。“Who is wrong” 一节：改期望值必须引用规格原文。

| 版本 | 结果 | commit |
|---|---|---|
| v1 | agent_try 1/3 | 467e4cc |
| v2 快照/预算/时序规范/折叠 | 1/3，token -43% | ba121d4 |
| v3 测试先行 | P0 开发集 6/8，token 翻倍 | 3612c4a（已删） |
| **v4 当前** | 开发集 7/8；两个留出集 9/15、9/15（和 v2 相同） | c929b04 |
| v5 规格字面期望值 | 留出集 9/15 vs 9/15 | 04f3e89（已删） |
| v4 + 独立参考模型对拍 | 18/30 → 19/30，token +28% | 5986a8a（已删） |

### 3.4 上下文（`context/manager.py`）

- 被后续 `write_file` 覆盖的旧版本 → 视图里折叠成一行（`--no-fold` 关）。
- 只保留最近 6 条 tool 输出全文，更早的省略（`--no-elide` 关）。
- 轨迹存“未折叠”的历史，但工具输出进历史前已经被 `compress_log`（3000 字符）/`truncate_middle`（4000）处理过。导出训练数据（P4）时注意，并且**要剥掉 submit 事件的 `data`**（含隐藏 tb 信息）。

### 3.5 ⚠️ Agent 侧的小 bug

- **✅ 已修：预算提醒可能永远不发**（devlog #20，commit afdf3a6）。原来条件是 `left == budget_warning_turns`，那一轮模型没调工具就 `continue` 跳过了；现在是 `0 < left <= N and not warned`（`loop.py:144`），回归测试是 `test_budget_warning_survives_a_turn_without_tool_calls`。已有 132 个 agent 样本里这个 bug 从没触发过。
- `no_tool_calls` / `max_turns` 这两个 stop_reason 默认配置下会被自动提交覆盖，results 里看不到。
- `list_files` 会列出 `.synth/TopModule.sv`，模型可能误以为是另一份设计。

### 3.6 用 ScriptedLLM 写离线回归测试（`tests/conftest.py:22-40`）

脚本每项是一轮：`str`（纯文本）或 `[(tool, args), ...]`。`llm.seen[k]` 是第 k+1 轮模型实际看到的视图快照。
范例见 `tests/test_agent.py:59-74`（自测通过后改坏 → 交快照）。**只用通用 RTL 构造，不用题目的 ref/test 内容。**

---

## 4. 评测基础设施（`cli.py` `evaluate.py` `llm/` `scripts/`）

```
rtlagent eval → _load_dotenv → _select_ids（--tasks / --failed-from / --passed-from + --seed 抽样）
  → 写 config.json → evaluate()：线程池并发，每个样本写一行 results.jsonl
  → summary.json（pass@k、失败分布、stop_reason、infra_errors、token、花费）
runs/<name>/：config.json  results.jsonl  summary.json  trajectories/<task>__s<k>.jsonl  workspaces/<task>__s<k>/
```

关键设计：**基础设施错误（API 失败）和模型错误分开记账**，用 `--resume` 补跑，**不能排除**——失败和难度相关，排除会让通过率虚高（devlog #9：85.2% 实际是 81.7%）。
LLM 客户端用流式请求（思考模型不会读超时，devlog #8），只对限流/超时/5xx 重试。

### 每日命令速查

| 命令 | 花钱？ |
|---|---|
| `uv run pytest -q` | 否 |
| `uv run python scripts/check_env.py -j 4` | 否 |
| `uv run python scripts/analyze_run.py agent_v4_heldout` | 否（失败分布 + 自测/隐藏四格表） |
| `uv run python scripts/compare_runs.py agent_v2_p0 agent_v4_p0` | 否（逐题 fixed/broke） |
| `uv run python scripts/show_traj.py agent_v4_heldout Prob045 [--full]` | 否（逐轮轨迹） |
| `uv run rtlagent regrade <run>` | 否，但**会改写**该运行的结果（有备份） |
| `RTLAGENT_ENABLE_THINKING=0 uv run rtlagent eval --mode agent --tasks ... --name <新名> -j 2` | **是** |
| `... --name <同名> --resume -j 2` | 只为补跑的样本 |

### ⚠️ 基础设施的坑

1. 忘加 `--resume` 重跑同名：命令会报错，但 `config.json` **已经被覆盖**（`cli.py:194-199` 先写，`evaluate.py:93-94` 才检查）。
2. `--resume` 口径不一致只打 warning；思考开关不参与比对 → 续跑忘加 `RTLAGENT_ENABLE_THINKING=0` 会混用口径。
3. `summary.json` 的 `usage` 只算最后一次进程；总成本要从 results.jsonl 加总。
4. `--tasks` 是“完整 id 或 `前缀_`”，`--exclude` 是 `startswith`：`--exclude Prob04` 会剔掉 Prob040～049。
5. 现有 runs 都没有 `submitted.sv` 和 `git_commit`，对旧 agent 运行 regrade 要小心。

---

## 5. 项目故事线和结论（devlog“主线”）

1. **先做可信的判分环境**（#1～#6）：环境误判比模型差更危险。
2. **评测数字先看分母**（#7～#10）：调用失败和难度相关；生成和判分解耦，环境修 bug 后可以免费 regrade。
3. **agent 的瓶颈是写可信的验证，不是写设计**（#11～#12）：30 轮里 23 轮在调自己的 tb；还会“自我确认”——改期望值迎合错误设计。
4. **测试先行消除了“改期望值迎合设计”**（#13～#14）：开发集 3/8 → 7/8。
5. **但在留出集上没有提升**（#15～#16）：v4 把“嘈杂的失败”变成了“干净但错误的通过”；剩下的错误是对规格的误读和规格没写的约定。“同一个模型再读一遍”也没用——**独立的只是上下文，不是能力**。
6. **结论**：qwen3.8-flash（不思考）上，上限由“读懂规格”决定。

| 关键数字 | 运行名 |
|---|---|
| single + 思考：83.2%（129/155） | `single_full` |
| single 不思考：67.7%（105/155） | `single_nothink` |
| agent v4 开发集 7/8（v2 同批 3/8） | `agent_v4_p0` / `agent_v2_p0` |
| agent v4 留出集 9/15、9/15 | `agent_v4_heldout(2)` |
| 同一批 30 道留出题：single 不思考 10、agent v4 18、single 思考 **21**（devlog #19） | 上面三组运行逐题对照 |

方法论教训（面试素材）：在诊断挑出来的题上验证 = 在训练集上测试；15 题 n=1 时 ±2 题是噪声；先确认改动真的生效了（v3a 的检查一次都没触发），再看数字。

---

## 6. 工作规则（HANDOFF §4 摘要）

1. **不泄露答案**：`*_ref.sv`、`*_test.sv` 内容和单题隐藏结果不能进 prompt/记忆，不加针对单题的提示。
2. **改 `env/` 后**：pytest + `check_env.py -j 4`（155/155）+ 对已有运行 regrade。
3. **实验口径**：一次运行不混用思考开关/模型/代码版本；每次改动用新的 `--name`，用 `compare_runs.py` 逐题对比。
4. **调用失败补跑，不排除**。
5. **控制成本**：先 3～5 题验证；超过 30 题前先在 devlog 写目的和预计 token。
6. **记录**：发现按“现象 → 原因 → 改动 → 教训”写进 devlog。

---

## 7. 下一步建议（按优先级）

> 完整的推进路线（M0～M4，含 token 预算、完成标准和“不做”清单）以 `HANDOFF.md` §6 为准，下面是摘要。

`$finish` 漏洞（#18）和预算提醒 bug（#20）已经修好。剩下的：

1. ✅ M0“误放”变异测试已完成（devlog #21）。下一步是 M1：预注册的同批对比。
2. 评测噪声：之后的对比至少 n=2 或扩大题量。
3. HANDOFF P2：错误经验库（`memory/base.py` 已留 `recall/record` 接口），**先划分“学经验的题”和“评测的题”**。
   注意 `loop.py:180` 每题结束都会把带隐藏判分结果的 outcome 交给 `memory.record`，评测题也一样，接真实记忆前要加“只读”模式。
4. 只在“读规格”这一步开思考：单次生成开思考是 83%，不开是 68%；同一批 30 题上开思考的单次生成也比 agent 多 3 题（#19）。
   现在思考开关是全局环境变量，`chat()` 不能按调用切换，要先改 `llm/client.py`。
5. P3 上下文消融、P4 轨迹导出（注意剥掉 submit 的 `data`）。

## 8. 第一周练习（全部离线）

- **D1**：跑通第 1 节；读 devlog 主线和 #11～#20。
- **D2**：`RTLEnv(task, keep_dir=...)` 跟踪 Prob034 一次完整 `step()`；读 devlog #18 和 commit 220d8b0，用 `git worktree add ../rtl-old 1696734` 开一个旧代码的 worktree 复现 `$finish` 漏洞，看三层检查各挡住了哪种写法，再试着找一个新的绕过方式（找到了先和导师对）。
- **D3**：用 `ToolContext + default_registry()` 手动当“模型”调工具：不写时钟的 tb、读 `dut.内部信号` 的 tb、缩进错误的 `edit_file`、带 latch 的设计。然后读 `tests/test_agent.py` 里的 `test_budget_warning_survives_a_turn_without_tool_calls`（#20），仿照它为 3.5 里的另一条小问题写一个 ScriptedLLM 测试。
- **D4**：`analyze_run.py agent_v4_heldout` 找一个“自测通过、隐藏失败”的样本，`show_traj.py --full` 看它的 `spec_trace.md` 哪里读错了，在 `runs/.../workspaces/<task>__s0/` 里用 `iverilog -g2012 TopModule.sv tb.sv && vvp a.out` 复现自测。
- **D5**：`git diff 35b4742 c929b04 -- src/rtlagent/agent/prompts.py` 看 prompt 演化；`git show 5986a8a` 看已删除的对拍代码；整理本周发现写成 devlog 草稿。

## 附：文档与代码不一致处

以下几条已在 commit 39f2b49 更正：测试数（现在 41）、HANDOFF 里 single_nothink 失败分布多算的 `synth_error`、`loop.py:35` 的 stop_reason 注释、
design.md 的路线图状态和“提醒一次”、README 里把 sv2v 列为必需依赖；另外更正了 devlog #15（留出集 1 是 5/10、4/5，Prob084 被改坏）和 #17b（受影响的是 4 个样本）。

还没改的：
- README 用 `--limit` 选题有偏差（devlog #15），应该用 `--failed-from/--seed`。
- `.env.example` 默认模型 `qwen3-coder-plus`，实际用的是 `qwen3.8-flash`。
- HANDOFF 是写给本地 AI agent 的，里面“在 `claude/affectionate-sagan-iqen9b` 上 push”等指令在其它分支/worktree 上不能照做。
