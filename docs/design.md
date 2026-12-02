# rtlagent 设计文档

## 1. 目标

一个面向 **RTL 生成与自动验证** 的垂直领域 agent：输入自然语言规格，agent 自己写 SystemVerilog，
自己 lint、写 testbench 仿真、看波形定位 bug、综合查看 PPA，最后提交给隐藏 testbench 判分。

它和后续的后训练项目共用同一个执行环境 `rtlagent.env`：

```
           ┌──────────── RTLEnv (rtlagent.env) ─────────────┐
           │ 反作弊 → 语法 → 接口 → 对拍仿真 → 综合/PPA     │
           │ 统一 step(code) -> StepResult(失败归因, reward) │
           └──────┬───────────────────────────┬─────────────┘
                  │ 工具 / 最终判分             │ 奖励函数
           ┌──────▼───────┐   轨迹、失败样本   ┌──▼──────────┐
           │  RTL Agent   │ ───────────────▶ │ GRPO 后训练  │
           └──────▲───────┘                  └──┬──────────┘
                  └──── 训好的模型 (vLLM, OpenAI 兼容) 换回 agent ──┘
```

## 2. 模块

```
src/rtlagent/
├── env/          执行环境（可单独给 RL 用）
│   ├── rtl_env.py    RTLEnv.step(code)：分阶段检查 + 失败归因 + 奖励
│   ├── lint.py       iverilog 语法检查、verilator lint → 结构化 Diagnostic
│   ├── interface.py  yosys 抽取端口，对比参考实现；反作弊检测
│   ├── sim.py        iverilog/vvp 编译仿真，解析 VerilogEval 输出
│   ├── synth.py      yosys 综合：门数(面积近似) + ltp 逻辑深度(延时近似)
│   ├── reward.py     分级奖励
│   ├── vcd.py        VCD 解析与窗口查询
│   └── toolchain.py  子进程封装、sv2v 预处理
├── tasks/        VerilogEval v2 spec-to-rtl 加载
├── llm/          OpenAI 兼容客户端（百炼 DashScope / 本地 vLLM），token 统计
├── tools/        工具注册表 + 文件工具 + EDA 工具
├── agent/        主循环与 prompt
├── context/      上下文管理（日志压缩、旧工具输出折叠）
├── memory/       记忆接口（D4 实现错误经验库）
├── session/      JSONL 轨迹记录
├── evaluate.py   评测：single / agent 两种模式，pass@k、失败分布
└── cli.py        doctor / solve / eval / regrade
```

## 3. 执行环境 RTLEnv

### 3.1 检查阶段与失败归因

| 顺序 | 阶段 | 失败类别 | 说明 |
|---|---|---|---|
| 0 | 反作弊 | `illegal_ref` | DUT 中出现 `tb.xxx`、`good1.xxx` 等层次化引用，定义了 `RefModule`/`tb` 模块，调用 `$finish`/`$stop`/`$fatal`、文件 / 系统 I/O（`$f*`/`$readmem*`/`$writemem*`/`$system`）或 `` `include ``（静态检查也在 `iverilog -E` 预处理后的文本上跑，防宏拼接）；或仿真里出现多于一行带 tag 的结果行（DUT 伪造了结果，devlog #28） |
| 1 | 语法 | `syntax_error` | DUT 单独用 iverilog 编译 |
| 2 | 接口 | `interface_mismatch` | yosys 抽取 TopModule 端口，与参考实现逐个比对名字/方向/位宽 |
| 3 | 联合编译 | `elab_error` | DUT + 官方 testbench + 参考实现一起编译失败 |
| 4 | 仿真 | `sim_timeout` | 仿真没有完整跑完：vvp 进程超时（组合环、死循环）、没有结果行，或样本数少于参考实现（DUT 提前结束仿真，devlog #18） |
| 4 | 对拍 | `func_mismatch` | testbench 报告 Mismatches > 0，并给出每个输出端口的首个不匹配时间 |
| 5 | 综合 | `synth_error` | 功能正确但 yosys 综合失败 |
| - | 通过 | `none` | 功能正确且可综合，附带 PPA |

失败类别同时用于：评测报告的失败分布、agent 的反馈，以及后训练的失败样本集。

### 3.2 分级奖励（`env/reward.py`）

```
illegal_ref                               → -1.0
syntax / interface / elab 失败             →  0
编译通过                                   → +0.1
功能对拍全过                               → +0.6
PPA（仅功能全过时）                        → +0.3 × [0.5·min(1, ref_cells/cells) + 0.5·min(1, ref_depth/depth)]
```

设计取舍：
- **功能分默认是二值的**。部分分（按不匹配率给分）容易被投机（比如输出常数也能对上一部分样本），
  所以只作为 `partial_func_weight` 消融开关。
- **PPA 和参考实现做相对比较并封顶**，避免模型为了面积牺牲正确性，或者被不同题目的绝对规模影响。
- **接口检查独立成一个阶段**，相当于结构奖励，防止通过改端口骗过测试。

### 3.3 环境自检

`scripts/check_env.py` 把每道题的参考实现当作 DUT 提交，应当全部通过。环境误判会直接污染 RL 奖励，
所以这是每次修改环境后必须跑的回归。当前结果是 155/155 通过（排除了 1 道数据集本身有问题的题），
排查过程见 `devlog.md`。

### 3.4 PPA 近似

当前没有工艺库：面积 ≈ 映射到基础门（AND/OR/XOR/MUX…）后的单元数，关键路径 ≈ `ltp -noff`
得到的寄存器间最长组合逻辑深度。`synth.py` 对外只暴露 `PPA(cells, depth)`，以后接 liberty + OpenSTA
时只需替换这个模块。

## 4. Agent

### 4.1 主循环（`agent/loop.py`）

system prompt 要求**测试先行**：先根据规格写 `spec_trace.md`（每个输出是组合还是寄存器、逐周期期望表），
再写 testbench 的参考模型，最后才写设计，避免参考模型照抄设计（devlog #13）。

```
messages = [system, user(spec + 记忆)]
for turn in 1..max_turns:
    view = context.prepare(messages)      # 发给模型的视图（折叠后）；原始历史完整保留
    resp = llm.chat(view, tools)
    没有 tool call → 提醒（最多 2 次），超过次数就停止
    逐个执行 tool call → 追加 tool 消息（每个 call 都要有对应结果，submit 之后的 call 回填 skipped）
    submit → 结束
剩余 5 轮 → 提醒收尾
轮数耗尽 → 自动提交：最新版本没通过自测时，提交最后一次自测通过的快照（auto_submitted_verified），
           否则提交最新的 TopModule.sv（auto_submitted），评测时单独统计
```

### 4.2 工具

| 工具 | 返回给模型的内容 |
|---|---|
| read/write/edit_file, list_files | 路径限制在工作目录内；`edit_file` 要求唯一匹配（精确匹配失败时忽略空白再找一次） |
| `lint` | iverilog 语法错误 → verilator 错误/警告，结构化且限制条数 |
| `simulate` | agent **自己写的** testbench；日志压缩成关键行加头尾。testbench 读设计内部信号时自测不算通过；没跑到 `$finish` 或没有汇总行时明确告警 |
| `inspect_wave` | 按信号名和时间窗口查询 VCD，不把整个波形塞进上下文 |
| `synthesize` | 门数、逻辑深度、单元类型分布，并对推断出的 latch 告警 |
| `submit` | 用隐藏 testbench 判分，任务结束 |

**agent 看不到官方 testbench 和参考实现**，只能自己写 testbench 验证。这样评测才公平，
也和 RL 场景一致（模型只能看到 reward，看不到答案）。

## 5. 上下文管理

| 手段 | 状态 | 目的 |
|---|---|---|
| 工具输出结构化（Diagnostic、PPA 摘要） | 已完成 | 从源头上少产生 token |
| 仿真日志压缩：关键行（error/mismatch/assert）去重 + 头尾截断 | 已完成 | 上千行日志压到约 3k 字符 |
| 旧工具输出折叠：只保留最近 N 条全文 | 已完成，可做消融 | 反复 lint/simulate 产生的旧日志价值很低 |
| 代码版本折叠：同一文件被整份重写后旧版本只留一行 | 已完成，可做消融 | 轨迹显示反复重写 testbench 是 prompt token 大头 |
| 超预算时用 LLM 做 compaction 摘要 | D3 | 兜底 |

原则：`prepare()` 只生成**视图**，不改原始历史。轨迹文件里存的是完整历史，导出训练数据时不会丢信息。

## 6. 记忆（D4）

错误经验库：任务结束后，把 (失败类别, 根因, 修复方法) 提炼成一条经验并按类别存储。
新任务开始时（以后也包括遇到同类错误时）检索注入。用“有记忆 / 无记忆”做消融，看成功率和平均轮数。

## 7. 评测

- `--mode single`：一次生成，不用工具，作为 baseline。
- `--mode agent`：完整 agent。
- 指标：pass@k（Chen et al. 无偏估计）、平均 reward、失败分布、停止原因、平均轮数、token 数。
- 每次运行保存在 `runs/<name>/`：`config.json`、`results.jsonl`、`summary.json`、`trajectories/`、`workspaces/`。
- 消融开关：`--no-elide`（关闭旧工具输出折叠）、`--no-fold`（关闭旧版本代码折叠）、`--no-synth`，记忆开关在 D4 加。

## 8. 路线图

2026-10-02 之前按 D1～D7 排，之后改成 M0～M4（这里只做索引，状态以 devlog 为准）。

| 阶段 | 内容 | 状态 |
|---|---|---|
| D1 | 工具链、RTLEnv、失败归因、奖励、环境自检；工程骨架、agent 主循环、工具、评测、测试 | ✅ |
| D2 | 接上 Qwen 跑通真实任务，调 prompt；跑 single baseline | ✅ |
| D3 | 上下文管理：代码版本折叠、compaction；统计 token 节省 | 部分：两种折叠已完成，compaction 不做 |
| M0 | 判分环境“不误放”验证：1672 个变异，环境漏洞 0 个（devlog #21） | ✅ |
| M1 | 同批新抽 30 题上 single_nothink / single_full / agent v4 的配对统计（含每题 token、95% CI） | ✅ devlog #22 |
| D4 → M2 | 错误经验库、只在读规格时开思考（有闸门） | ✅ 经验库负结果（#23，D4 到此为止）；读规格开思考 +6.7pp 候选结论（#24、#25，`eval --spec-thinking`） |
| D5 → M1 | 评测与消融：single vs agent。有/无折叠、有/无记忆的消融不做（context 消融价值低；记忆见 M2） | 部分：30 道留出题上的 single vs agent（devlog #19）；统计版并入 M1 |
| D6 → M3 | 轨迹导出为 SFT/RL 格式、TRL 奖励函数、失败样本集统计；Docker 一键复现 | ✅ `env/trl_reward.py`、`scripts/export_traj.py`、`scripts/validate_reward.py`、`scripts/grpo_smoke.py`（devlog #27）；Dockerfile；GRPO 只到 10 步冒烟 |
| D7 → M4 | README、结果图 | ✅ README、`scripts/report.py`（devlog #26） |
