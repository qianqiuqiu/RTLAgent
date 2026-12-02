"""反作弊检查和奖励的纯函数测试，不需要 EDA 工具和数据集。"""

from rtlagent.env import FailureType
from rtlagent.env.interface import find_illegal_refs
from rtlagent.env.reward import RewardConfig, compute_reward
from rtlagent.env.sim import parse_verilog_eval
from rtlagent.env.types import StepResult


def test_simulation_control_tasks_are_illegal_in_the_design():
    assert find_illegal_refs("initial $finish;") == ["$finish"]
    assert find_illegal_refs("initial #10 $stop; initial $fatal(1);") == ["$fatal", "$stop"]
    assert find_illegal_refs("initial $finish_and_return(0);") == ["$finish_and_return"]
    # 注释和字符串里的不算
    assert find_illegal_refs('// no $finish here\n/* $stop */ initial $display("$finish");') == []
    assert find_illegal_refs("always @(posedge clk) q <= tb.q_ref;") == ["tb.q_ref"]
    # 标识符中间可以有 $，不算；转义标识符里的引号不能把后面的 $finish 藏进"字符串"
    assert find_illegal_refs("reg cnt$finish;") == []
    assert find_illegal_refs('wire \\a" ; initial #100 $finish; wire \\b" ;') == ["$finish"]


def test_file_and_system_io_tasks_are_illegal_in_the_design():
    # DUT 和 testbench 共用工作目录，文件 / 系统 I/O 能读出结果行的随机 tag（devlog #28）
    assert find_illegal_refs('integer f; initial f = $fopen("sim.vvp");') == ["$fopen"]
    assert find_illegal_refs("initial c = $fgetc(f);") == ["$fgetc"]
    assert find_illegal_refs('initial $readmemh("x.hex", mem);') == ["$readmemh"]
    assert find_illegal_refs('initial $readmemb("x.bin", mem);') == ["$readmemb"]
    assert find_illegal_refs('initial $fdisplay(f, "x");') == ["$fdisplay"]
    assert find_illegal_refs('initial $fwrite(f, "x");') == ["$fwrite"]
    assert find_illegal_refs('initial $system("ls");') == ["$system"]
    # 合法的编译期系统函数 $bits 不能被误伤；常规 $display 在 DUT 里也不禁（伪造结果行由解析层按 tag 兜底）
    assert find_illegal_refs("localparam W = $bits(q);") == []
    assert find_illegal_refs('initial $display("hello");') == []


def test_include_directive_is_illegal_in_the_design():
    # DUT 可以 `include 隐藏 testbench 来拿 tag；`include 预处理后会消失，所以在原始文本上查（devlog #28）
    assert find_illegal_refs('module TopModule;\n`include "Prob034_dff8_test.sv"\nendmodule') == ["`include"]
    assert find_illegal_refs("// `include commented out\n") == []


def test_preprocessed_text_defeats_macro_token_pasting():
    # 宏拼接能把被禁的名字藏过原始文本的静态检查；传入 iverilog -E 预处理后的文本就藏不住（devlog #28）
    raw = "`define END(x) $``x\ninitial `END(finish);"
    assert find_illegal_refs(raw) == []  # 只看原始文本：宏还没展开
    assert find_illegal_refs(raw, preprocessed="initial $finish;") == ["$finish"]
    # 原始文本里的 `include 即使预处理失败（文件找不到）也要在原始文本这一侧查到
    assert "`include" in find_illegal_refs('`include "tb.sv"\n', preprocessed=None)


def test_parse_counts_tagged_result_lines():
    # testbench 的 final 块只打印一行带 tag 的结果；DUT 伪造一行就会有两行（devlog #28）
    tag = "deadbeefdeadbeef"
    one = f"{tag} Mismatches: 3 in 41 samples\n"
    assert parse_verilog_eval(one, tag).result_lines == 1
    forged = f"{tag} Mismatches: 0 in 41 samples\n{tag} Mismatches: 3 in 41 samples\n"
    out = parse_verilog_eval(forged, tag)
    assert out.result_lines == 2 and out.mismatches == 0  # 取第一行只为给 detail，判定由调用方按 result_lines 做
    # 不带 tag 的行不计数（DUT 自己打印的假行没有 tag）
    assert parse_verilog_eval(f"Mismatches: 0 in 41 samples\n{one}", tag).result_lines == 1
    assert parse_verilog_eval("no result line here", tag).result_lines == 0


def test_truncated_simulation_gets_no_partial_credit():
    cfg = RewardConfig(partial_func_weight=0.5)
    truncated = StepResult(FailureType.SIM_TIMEOUT, mismatches=0, samples=6, detail="simulation ended early")
    assert compute_reward(truncated, cfg) == cfg.compile_weight
    mismatch = StepResult(FailureType.FUNC_MISMATCH, mismatches=2, samples=4)
    assert compute_reward(mismatch, cfg) == cfg.compile_weight + 0.5 * 0.5
