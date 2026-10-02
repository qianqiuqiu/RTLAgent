# 开发日志

记录遇到的问题、原因和处理方式。这些都是面试时可以讲的素材。

## D1

### 1. 环境自检：参考答案一开始只有 145/156 通过
写完 RTLEnv 后，把每道题的参考实现当作 DUT 提交，理论上应该全过。实际只过了 145 道。
逐一排查，发现 4 类问题：

**(a) yosys 导出端口失败：缺少 `proc`**
`write_json` 不支持带 process（always 块）的模块，需要先 `proc`。修复之前，所有带 always 的题都
会静默跳过接口检查。这个 bug 不会让任何题判错，所以只看通过率完全发现不了，是在打印
“端口抽取失败的题目列表”时才发现的。
→ 教训：降级路径（检查失败就跳过）一定要有统计，否则会悄悄失效。

**(b) yosys 0.33 对 SystemVerilog 支持不全（7 题）**
- `always_comb` 里 case 没写 default，yosys 直接报 “Latch inferred” 错误（iverilog 没问题）；
- 不支持 `States'(expr)` 这种枚举类型转换。
→ 先用 sv2v 把 SV 转成 Verilog-2005 再交给 yosys（业界常见做法）。另外加了兜底：
  如果参考实现本身综合不了，就跳过该题的 PPA 阶段，不惩罚 DUT。

**(c) testbench 自带的 TIMEOUT（3 题）**
这几题 testbench 的激励比内置 1e6 ps 超时还长，连参考实现都会打印 TIMEOUT，但统计结果
（Mismatches: 0 in 200000 samples）是完整有效的。官方脚本遇到 TIMEOUT 就判失败，
也就是说这几题在官方口径下谁都过不了。
→ 改成只有“仿真进程被杀”才算超时，testbench 的 TIMEOUT 交给 Mismatches 行判定。
  这和官方口径不同，对比论文数字时要注明。

**(d) 数据集 bug：Prob099_m2014_q6c**
参考实现的端口是 Y1/Y3，testbench 连接的却是 Y2/Y4，规格里两种都出现了。任何答案都过不了，
所以加入 `KNOWN_BROKEN` 排除。

最终结果：155/155 通过，所有题都能抽取端口、算出参考 PPA。

### 2. 隐含假设：规格没写初始值，参考实现却有 `initial q = 0`
Prob034_dff8 的规格只说“8 个 D 触发器”，参考实现却写了 `initial q = 8'h0`，testbench 在第一个
时钟沿就比较输出，没有初始化的设计会在 t=5 出现 1 个不匹配（X vs 0）。
→ 这类失败 agent 自己写 testbench 很难发现，因为规格里根本没提。以后可以：
  在 prompt 里提示“寄存器给确定的初值”，或者在经验库里沉淀成一条经验，并在消融中观察效果。

### 3. 反作弊
DUT 写 `assign out = tb.out_ref;` 就能直接读到参考答案，iverilog 是允许层次化引用的。
→ 加了第 0 阶段的检测，奖励为 -1；`submit` 工具也会提前拦截并提示模型修改。
对 RL 来说这是必须的，否则模型很可能学会这个捷径。

### 4. 测试里的假 LLM 存了消息引用
主循环会在同一个 list 上继续追加消息，假模型记录的“第 n 轮看到的消息”就被后面的内容覆盖了。
→ 存快照。真实客户端没问题（请求会立即序列化），但如果以后做异步或缓存要注意这一点。

## D2

### 5. 换到 Mac 后自检 155 题全部 elab_error：iverilog 版本差异
本地 Homebrew 装的 iverilog 比云端的 12.0 新，自检全部报
`Unable to bind wire/reg/memory 'tb_mismatch' in 'tb'`。
原因是 VerilogEval 的 testbench 在 `$dumpvars(...)` 里引用了 `tb_mismatch`，而这个 wire 在后面才声明。
iverilog 12 容忍这种前向引用，更新的版本直接报错（官方 README 也要求 iverilog 12）。
→ 仿真前把 testbench 复制一份，从 `$dumpvars` 里去掉 `tb_mismatch`（只影响 VCD 记录哪些信号，不影响判分）。
  在云端从源码编译 iverilog 14.0-devel，复现了同样的报错，修复后 155/155 通过。
→ 教训：评测环境的工具版本本身就是实验条件。环境自检要在每台新机器上先跑一遍，
  Docker 镜像要固定工具版本。

### 6. 没有 sv2v 时的兜底
Mac 上 sv2v 不好装。没有 sv2v 时，退回轻量改写（`always_comb` → `always @*`），
这样 yosys 能正常推断 latch 而不是报错。去掉 sv2v 跑自检仍然是 155/155，只有 2 道用了枚举类型转换的题
抽不出端口（会自动跳过接口检查，不会误判）。

### 7. 第一份全量 single baseline：数字不能直接用
qwen3.8-flash，155 题：pass@1 = 74.2%，但其中 20 题是 API 调用失败（no_result），不是模型做错。
排除后是 115/135 = 85.2%。另外平均输出 1505 token，对写一个小模块来说太多，推测默认开了思考模式。
→ 区分“基础设施错误”和“模型错误”：summary 单列 infra_errors 和排除后的通过率；`--resume` 只补跑出错的样本。
→ 记录 finish_reason 与思考长度，判断 syntax_error 是否其实是输出被截断。
→ 重试只针对限流、超时和 5xx，指数退避加抖动；4xx 直接失败。
→ 教训：评测数字要先确认“分母”对不对，再谈模型能力。

### 8. 思考模型 + 非流式请求 = 超时后整段重来
补跑那 20 道题花了 20 多分钟还没跑完。原因是思考模型在难题上要想很久，非流式请求必须等完整响应，
超过 300 秒就超时，然后最多重试 5 次，每次都从头生成：最坏情况下一道题能卡将近半小时。
而且越难的题越容易超时，所以被 `--resume` 反复补跑的偏偏都是最难的题。
→ 改成流式请求：只要模型还在输出 token（包括思考内容），就不会触发读超时。
→ 超时重试最多 1 次（重试代价是整段重新生成），限流 / 5xx 仍然按指数退避重试。
→ 用 MockTransport 模拟 SSE 服务端写了离线测试：分片到达的工具调用参数、重复携带的函数名、
  末尾单独的 usage 分片。

### 9. "排除调用失败"并不中立：失败和难度相关
补跑完 18/20 道超时题，只过了 10 道（56%），远低于前 135 道的 85%。全量结果是 125/153 = 81.7%，
之前报的"排除调用失败后 85.2%"偏高了。原因是超时和难度正相关：越难的题想得越久，越容易超时，
排除它们等于偷偷去掉了难题。
→ 教训：缺失数据不是随机缺失时，"直接排除"会带来偏差。正确做法是补跑到没有调用失败，
  而不是用排除后的数字做结论。`pass_rate_excl_infra_errors` 只用于判断补跑前的大致情况。

另一个观察：补跑这 18 道平均每道 16k 输出 token，超过了 max_tokens=8192，但没有一道被截断
（finish_reason 都不是 length）。说明在这个服务上 max_tokens 很可能不限制思考部分，
思考长度要用别的参数控制（待在控制台文档里确认）。

### 10. 判分环境的 bug：把 iverilog 的 "sorry" 警告当成了语法错误
分析 baseline 的 16 个 syntax_error 时，3 个的报错是
`sorry: constant selects in always_* processes are not fully supported (...sensitive to all bits...)`。
在 iverilog 12 和 14 上复现：返回码都是 0，编译成功，这只是“敏感列表会包含所有位”的提示。
而解析器把所有 `sorry:` 一律判成错误，这几道题可能本来就是对的。
环境自检没发现它，因为参考实现恰好都没触发这条提示。
→ 改为以返回码为准：返回码 0 时所有输出都是警告；非 0 时 error 和 sorry 才算错误。
→ 新增 `rtlagent regrade RUN`：模型输出都保存在轨迹里，判分是确定性的，修好环境后直接重新判分，
  不需要重新调用模型（零成本）。原结果备份为 results.before_regrade.jsonl。
→ 教训：(1) 用参考答案做自检只能证明“不会误杀正确答案”的一部分，覆盖不了参考答案没用到的写法；
  (2) 把“生成”和“判分”解耦，保存原始输出，环境修 bug 后历史实验可以免费重算。
  对 RL 同样关键：奖励函数有 bug 时，已采样的轨迹可以重新打分。

## D3

### 11. 第一条真实 agent 轨迹：30 轮里 23 轮在调试自己写的 testbench
agent_try（qwen3.8-flash，不思考，3 道 single 失败题）：1/3 通过，平均每题 7.3 万 prompt token、2351 completion token。
用 `scripts/show_traj.py` 逐轮看 Prob045_edgedetect2：
- 第 1 轮写出的 16 行设计很可能就是对的；
- 第 2～23 轮反复修 testbench（整份重写 6 次、局部修改 6 次），不匹配全是 **testbench 采样时序问题**
  （在时钟上升沿采样，和寄存器更新抢跑），agent 自己也说了 "testbench sampling artifact"；
- 第 24 轮 `Mismatches: 0`，**通过了却没提交**；第 26 轮又去改设计，改坏了；第 30 轮耗尽，交上去的是坏版本。
Prob034_dff8：lint 修好了 `output reg`，自测通过就提交，但 testbench 跳过了第一个时钟沿，没发现 X 初值（devlog #2）。

改进（都有回归测试）：
→ testbench 时序规范写进 prompt：下降沿给输入、下一个下降沿比较；对不上时先怀疑 testbench。
→ 自测通过（`Mismatches: 0` 且没有失败行）时给 TopModule.sv 做快照，并明确提示可以提交。
→ 轮数耗尽时，如果最新版本没通过自测，提交最后一次通过的快照（stop_reason=auto_submitted_verified）。
→ 剩余 5 轮时提醒 agent 收尾。
→ 上下文：同一文件被 write_file 整份重写后，旧版本在视图里折叠成一行（只折叠后面还有 write 的版本，
  edit_file 的基础版本保留）。这条轨迹里 prompt token 主要来自 9 次整份写入。
→ 教训：在 RTL 场景里，agent 的瓶颈不是"写设计"，而是"写一个可信的验证"。
  验证本身会出错，所以需要明确的停止条件和"最佳版本"兜底。

### 12. agent v2：token 降了 43%，但 Prob045 暴露出更深的问题——自我确认
agent_v2 在同样 3 道题上：通过 1/3（不变），平均 prompt token 72.7k → 41.5k（-43%），Prob045 从 30 轮降到 17 轮。
但 Prob045 仍然失败。对照规格：输出应该在跳变的**下一拍**置 1（寄存器输出），agent 写成了组合逻辑（早一拍）。
testbench 报不匹配时，agent 认为是 testbench 写错了，把期望值改成和设计一致，然后“自测通过”。
→ 设计和测试由同一个模型基于同一个误解写出，自测通过不能证明正确。下一步：先根据规格写逐周期期望表，
  testbench 从表推出；修改期望值必须引用规格原文（见 HANDOFF.md P0）。
