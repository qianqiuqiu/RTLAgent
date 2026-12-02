"""用 httpx2.MockTransport 模拟 OpenAI 兼容服务端，离线测试流式解析与重试。"""

import json

import httpx2
import pytest

from rtlagent.llm import client as client_mod
from rtlagent.llm.client import LLMClient, LLMConfig


def _sse(chunks):
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


def _chunk(delta=None, finish=None, usage=None):
    c = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": []}
    if delta is not None or finish is not None:
        c["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
    if usage:
        c["usage"] = usage
    return c


def _client(handler, **cfg):
    return LLMClient(LLMConfig(base_url="http://test/v1", **cfg), http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)


def test_stream_assembles_content_reasoning_and_tool_calls():
    chunks = [
        _chunk({"role": "assistant", "reasoning_content": "let me "}),
        _chunk({"reasoning_content": "think"}),
        _chunk({"content": "ok"}),
        # 工具调用参数分多片到达；name 在每片里都重复（某些服务的行为）
        _chunk({"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "lint", "arguments": '{"pa'}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"name": "lint", "arguments": 'th": "a.sv"}'}}]}),
        _chunk({"tool_calls": [{"index": 1, "id": "c2", "type": "function", "function": {"name": "submit", "arguments": "{}"}}]}),
        _chunk(finish="tool_calls"),
        _chunk(usage={"prompt_tokens": 11, "completion_tokens": 22, "total_tokens": 33}),
    ]
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return _sse(chunks)

    r = _client(handler).chat([{"role": "user", "content": "hi"}], tools=[])
    assert seen["stream"] is True and seen["stream_options"] == {"include_usage": True}
    assert r.content == "ok" and r.reasoning == "let me think"
    assert [(c.id, c.name, c.arguments) for c in r.tool_calls] == [("c1", "lint", '{"path": "a.sv"}'), ("c2", "submit", "{}")]
    assert r.finish_reason == "tool_calls" and (r.prompt_tokens, r.completion_tokens) == (11, 22)


def test_non_stream_mode():
    def handler(req):
        assert "stream" not in json.loads(req.content)
        return httpx2.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "length",
                         "message": {"role": "assistant", "content": "module", "reasoning_content": "hmm"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        })

    r = _client(handler, stream=False).chat([{"role": "user", "content": "hi"}])
    assert r.content == "module" and r.reasoning == "hmm" and r.finish_reason == "length"


def test_retries_rate_limit_but_not_bad_request():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx2.Response(429, json={"error": {"message": "rate limited"}})
        return _sse([_chunk({"content": "ok"}, finish="stop")])

    assert _client(handler).chat([{"role": "user", "content": "x"}]).content == "ok"
    assert calls["n"] == 3

    calls["n"] = 0

    def bad(req):
        calls["n"] += 1
        return httpx2.Response(400, json={"error": {"message": "url error"}})

    with pytest.raises(Exception):
        _client(bad).chat([{"role": "user", "content": "x"}])
    assert calls["n"] == 1


def test_timeout_retried_at_most_once():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        raise httpx2.ReadTimeout("slow", request=req)

    with pytest.raises(Exception) as ei:
        _client(handler).chat([{"role": "user", "content": "x"}])
    assert "Timeout" in type(ei.value).__name__
    assert calls["n"] == 2  # 首次 + 1 次重试


def test_per_call_extra_body_overrides_config_for_that_call_only():
    from rtlagent.llm.client import LLMClient, LLMConfig, LLMResponse

    c = LLMClient(LLMConfig(extra_body={"enable_thinking": False, "other": 1}))
    seen = []
    c._create_stream = lambda kw: (seen.append(kw.get("extra_body")), LLMResponse("x", [], "stop"))[1]
    c.chat([{"role": "user", "content": "hi"}], extra_body={"enable_thinking": True})
    c.chat([{"role": "user", "content": "hi"}])
    assert seen == [{"enable_thinking": True, "other": 1}, {"enable_thinking": False, "other": 1}]
    assert c.cfg.extra_body == {"enable_thinking": False, "other": 1}
