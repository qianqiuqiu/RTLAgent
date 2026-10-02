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
