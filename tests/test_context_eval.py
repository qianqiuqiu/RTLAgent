import json
from rtlagent.context import ContextConfig, ContextManager, compress_log, truncate_middle
from rtlagent.evaluate import extract_code, pass_at_k, summarize


def test_truncate_and_compress():
    text = "\n".join(f"line {i}" for i in range(2000))
    t = truncate_middle(text, 500)
    assert len(t) < 600 and "omitted" in t and t.startswith("line 0")
    log = text + "\nMISMATCH at time 1234: q expected 1 got 0\n" + text
    c = compress_log(log, max_chars=800)
    assert "MISMATCH at time 1234" in c.split("[raw log")[0]


def test_old_tool_outputs_are_elided_but_history_untouched():
    msgs = [{"role": "system", "content": "s"}]
    for i in range(10):
        msgs.append({"role": "tool", "tool_call_id": str(i), "content": f"out{i}\n" + "x" * 1000})
    cm = ContextManager(ContextConfig(keep_recent_tool_outputs=3))
    view = cm.prepare(msgs)
    assert sum("elided" in m["content"] for m in view) == 7
    assert view[-1]["content"] == msgs[-1]["content"]
    assert all("elided" not in m["content"] for m in msgs)  # 原始历史不变
    assert cm.stats.saved_chars > 6000


def test_extract_code_and_pass_at_k():
    text = "blah\n```verilog\nmodule Helper; endmodule\n```\n```systemverilog\nmodule TopModule(); endmodule\n```"
    assert "TopModule" in extract_code(text)
    assert pass_at_k(5, 0, 1) == 0 and pass_at_k(5, 5, 1) == 1
    assert abs(pass_at_k(10, 3, 1) - 0.3) < 1e-9
    rows = [
        {"task_id": "a", "functional_pass": True, "reward": 1, "failure": "none"},
        {"task_id": "a", "functional_pass": False, "reward": 0, "failure": "syntax_error"},
        {"task_id": "b", "functional_pass": False, "reward": 0.1, "failure": "func_mismatch"},
        {"task_id": "b", "functional_pass": False, "reward": 0.1, "failure": "func_mismatch"},
    ]
    s = summarize(rows, 2)
    assert s["pass@1"] == 0.25 and s["failure_distribution"]["func_mismatch"] == 2


def test_evaluate_single_mode_end_to_end(tmp_path):
    """用"抄参考答案"的假模型跑通评测流水线：结果文件、汇总、并发。"""
    import json

    from rtlagent.env import missing_tools
    from rtlagent.evaluate import EvalConfig, evaluate
    from rtlagent.llm.client import LLMResponse, UsageStats
    from rtlagent.tasks import load_tasks

    if missing_tools():
        import pytest

        pytest.skip("missing EDA tools")
    tasks = load_tasks(limit=4)
    answers = {t.spec.strip(): t.ref_path.read_text().replace("RefModule", "TopModule") for t in tasks}

    class Oracle:
        usage = UsageStats()

        def chat(self, messages, tools=None):
            spec = next(s for s in answers if s in messages[0]["content"])
            r = LLMResponse(f"```verilog\n{answers[spec]}\n```", [], "stop", 100, 50)
            self.usage.add(r)
            return r

    summary = evaluate(Oracle, tasks, tmp_path, EvalConfig(mode="single", samples=2, workers=4, with_synth=False))
    assert summary["pass@1"] == 1.0 and summary["tasks"] == 4
    rows = [json.loads(ln) for ln in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 8 and len(list((tmp_path / "trajectories").iterdir())) == 8


def test_dotenv_strips_quotes(tmp_path, monkeypatch):
    import os

    from rtlagent import cli

    (tmp_path / ".env").write_text("DASHSCOPE_API_KEY=\"sk-abc\"\nexport RTLAGENT_MODEL='qwen-x'\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("RTLAGENT_MODEL", raising=False)
    cli._load_dotenv()
    assert os.environ["DASHSCOPE_API_KEY"] == "sk-abc"
    assert os.environ["RTLAGENT_MODEL"] == "qwen-x"


def test_evaluate_aborts_on_auth_error(tmp_path):
    from rtlagent.evaluate import EvalConfig, evaluate
    from rtlagent.llm.client import UsageStats
    from rtlagent.tasks import load_tasks

    class AuthenticationError(Exception):
        pass

    class BadKey:
        usage = UsageStats()
        calls = 0

        def chat(self, messages, tools=None):
            BadKey.calls += 1
            raise AuthenticationError("401 invalid_api_key")

    tasks = load_tasks(limit=10)
    s = evaluate(BadKey, tasks, tmp_path, EvalConfig(mode="single", workers=1, with_synth=False))
    assert BadKey.calls == 1
    assert s["stop_reasons"]["aborted"] == 9


def test_base_url_normalized():
    from rtlagent.llm.client import LLMConfig

    u = "https://ws-x.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
    assert LLMConfig(base_url=u + "/chat/completions").base_url == u
    assert LLMConfig(base_url=u + "/").base_url == u


def test_resume_reruns_only_infra_errors(tmp_path):
    from rtlagent.env import missing_tools
    from rtlagent.evaluate import EvalConfig, evaluate
    from rtlagent.llm.client import LLMResponse, UsageStats
    from rtlagent.tasks import load_tasks

    if missing_tools():
        import pytest

        pytest.skip("missing EDA tools")
    tasks = load_tasks(limit=4)
    answers = {t.spec.strip(): t.ref_path.read_text().replace("RefModule", "TopModule") for t in tasks}

    class Flaky:
        """前两次调用超时，之后正常。"""
        usage = UsageStats()
        calls = 0

        def chat(self, messages, tools=None):
            Flaky.calls += 1
            if Flaky.calls <= 2:
                raise TimeoutError("read timeout")
            spec = next(s for s in answers if s in messages[0]["content"])
            return LLMResponse(f"```verilog\n{answers[spec]}\n```", [], "stop", 1, 1)

    cfg = EvalConfig(mode="single", workers=1, with_synth=False)
    s1 = evaluate(Flaky, tasks, tmp_path, cfg)
    assert s1["infra_errors"] == 2 and s1["pass_rate_excl_infra_errors"] == 1.0
    s2 = evaluate(Flaky, tasks, tmp_path, cfg, resume=True)
    assert s2["infra_errors"] == 0 and s2["pass@1"] == 1.0
    assert Flaky.calls == 6  # 只补跑了 2 道
    lines = (tmp_path / "results.jsonl").read_text().splitlines()
    assert len(lines) == 4


def test_retryable_classification():
    from rtlagent.llm.client import _retryable

    class E(Exception):
        def __init__(self, code):
            self.status_code = code

    assert _retryable(TimeoutError()) and _retryable(E(429)) and _retryable(E(503))
    assert not _retryable(E(400)) and not _retryable(E(401))


def test_regrade_rescores_saved_outputs(tmp_path):
    """先用一个"坏环境"判分，再 regrade，结果应该被修正，而且不调用模型。"""
    import json

    from rtlagent.env import missing_tools
    from rtlagent.evaluate import EvalConfig, evaluate, regrade
    from rtlagent.llm.client import LLMResponse, UsageStats
    from rtlagent.tasks import load_tasks

    if missing_tools():
        import pytest

        pytest.skip("missing EDA tools")
    tasks = load_tasks(limit=3)
    answers = {t.spec.strip(): t.ref_path.read_text().replace("RefModule", "TopModule") for t in tasks}

    class Oracle:
        usage = UsageStats()

        def chat(self, messages, tools=None):
            spec = next(s for s in answers if s in messages[0]["content"])
            return LLMResponse(f"```verilog\n{answers[spec]}\n```", [], "stop", 1, 1)

    evaluate(Oracle, tasks, tmp_path, EvalConfig(mode="single", workers=1, with_synth=False))
    # 模拟"当时环境有 bug、判错了"
    path = tmp_path / "results.jsonl"
    rows = [json.loads(ln) for ln in path.read_text().splitlines()]
    for r in rows:
        r.update(failure="syntax_error", functional_pass=False, reward=0.0)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    summary, changes = regrade(tmp_path, with_synth=False)
    assert len(changes) == 3 and summary["pass@1"] == 1.0 and summary["regraded"]
    assert (tmp_path / "results.before_regrade.jsonl").exists()


def test_superseded_writes_are_folded_in_view_only():
    import json

    from rtlagent.context import ContextConfig, ContextManager

    def write(path, content, cid):
        return {"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "write_file",
                                                         "arguments": json.dumps({"path": path, "content": content})}}]}

    big = "x\n" * 300
    msgs = [
        {"role": "system", "content": "s"},
        write("tb.sv", big + "v1", "a"),
        write("TopModule.sv", big + "d1", "b"),
        write("./tb.sv", big + "v2", "c"),   # 同一文件，路径写法不同
    ]
    cm = ContextManager(ContextConfig(elide_old_tool_outputs=False))
    view = cm.prepare(msgs)
    args = [json.loads(m["tool_calls"][0]["function"]["arguments"]) for m in view[1:]]
    assert "superseded" in args[0]["content"]          # tb.sv v1 被折叠
    assert args[1]["content"].endswith("d1")            # TopModule.sv 只有一版，保留
    assert args[2]["content"].endswith("v2")            # 最新版保留
    assert json.loads(msgs[1]["tool_calls"][0]["function"]["arguments"])["content"].endswith("v1")  # 原始历史不变
    assert cm.stats.folded_writes == 1 and cm.stats.saved_chars > 500


def test_eval_task_sampling_is_seeded_and_excludes(tmp_path, monkeypatch):
    import argparse

    from rtlagent import cli

    run = tmp_path / "base"
    run.mkdir()
    rows = [{"task_id": f"Prob{i:03d}_x", "sample": 0, "functional_pass": i % 3 == 0} for i in range(1, 31)]
    (run / "results.jsonl").write_text("\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(cli, "RUNS_DIR", tmp_path)
    ns = dict(tasks=None, failed_from="base", passed_from="base", n_failed=4, n_passed=2, seed=1, exclude=["Prob001", "Prob002"])
    a = cli._select_ids(argparse.Namespace(**ns))
    assert a == cli._select_ids(argparse.Namespace(**ns))  # 同一个 seed 结果相同
    failed, passed = a[:4], a[4:]
    assert len(failed) == 4 and len(passed) == 2
    assert all(int(t[4:7]) % 3 for t in failed) and all(int(t[4:7]) % 3 == 0 for t in passed)
    assert not {"Prob001_x", "Prob002_x"} & set(a)
    assert a != cli._select_ids(argparse.Namespace(**{**ns, "seed": 2}))


def test_resume_compares_args_without_resume_and_workers():
    from rtlagent import cli

    a = ["eval", "--tasks", "Prob045", "--name", "x", "-j", "4"]
    assert cli._run_args(a) == cli._run_args(a[:-2] + ["--resume", "-j", "2"])
    assert cli._run_args(a) != cli._run_args(a + ["--no-fold"])
    assert cli._git_commit() is None or len(cli._git_commit()) >= 7
