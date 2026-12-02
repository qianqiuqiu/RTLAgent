"""OpenAI 兼容的 chat 客户端。

默认指向阿里云百炼 (DashScope) 兼容模式；把 base_url 换成本地 vLLM 即可评测后训练出来的模型，
agent 其余部分不用改。
"""

from __future__ import annotations

import os
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


@dataclass
class LLMConfig:
    model: str = field(default_factory=lambda: os.environ.get("RTLAGENT_MODEL", "qwen3-coder-plus"))
    base_url: str = field(default_factory=lambda: os.environ.get("RTLAGENT_BASE_URL", DASHSCOPE_BASE_URL))
    api_key_env: str = "DASHSCOPE_API_KEY"
    temperature: float = 0.2
    max_tokens: int = field(default_factory=lambda: int(os.environ.get("RTLAGENT_MAX_TOKENS", "8192")))
    timeout: float = field(default_factory=lambda: float(os.environ.get("RTLAGENT_TIMEOUT", "300")))
    max_retries: int = 5
    max_timeout_retries: int = 1  # 超时重试代价很高（整段重新生成），单独限制次数
    # 流式请求：思考模型生成很久时，只要还在出 token 就不会触发读超时
    stream: bool = field(default_factory=lambda: os.environ.get("RTLAGENT_STREAM", "1") not in ("0", "false"))
    # 例如 {"enable_thinking": False}；也可用环境变量 RTLAGENT_ENABLE_THINKING=0/1 设置
    extra_body: dict[str, Any] = field(default_factory=lambda: _thinking_from_env())
    # 单价（元 / 百万 token），以百炼控制台为准；不填则只统计 token
    price_in: float | None = field(default_factory=lambda: _float_env("RTLAGENT_PRICE_IN"))
    price_out: float | None = field(default_factory=lambda: _float_env("RTLAGENT_PRICE_OUT"))

    def __post_init__(self) -> None:
        self.base_url = normalize_base_url(self.base_url)


def normalize_base_url(url: str) -> str:
    """控制台常给出完整的 .../v1/chat/completions，而 SDK 会自己拼接 /chat/completions，这里去掉。"""
    url = url.strip().rstrip("/")
    for suffix in ("/chat/completions", "/completions"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
    return url


def _thinking_from_env() -> dict[str, Any]:
    v = os.environ.get("RTLAGENT_ENABLE_THINKING")
    if v is None or v == "":
        return {}
    return {"enable_thinking": v.lower() in ("1", "true", "yes")}


def _retryable(e: Exception) -> bool:
    """限流 / 超时 / 连接错误 / 5xx 可以重试；鉴权、参数、地址等 4xx 重试也没用。"""
    status = getattr(e, "status_code", None)
    return status is None or status == 429 or status >= 500


def _float_env(name: str) -> float | None:
    v = os.environ.get(name)
    return float(v) if v else None


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # 原始 JSON 字符串，由工具层负责解析与报错


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall]
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning: str | None = None  # 思考模式的推理内容（不回传给模型）

    def to_message(self) -> dict:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]
        return msg


@dataclass
class UsageStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, r: LLMResponse) -> None:
        with self._lock:
            self.calls += 1
            self.prompt_tokens += r.prompt_tokens
            self.completion_tokens += r.completion_tokens

    def cost(self, cfg: LLMConfig) -> float | None:
        if cfg.price_in is None or cfg.price_out is None:
            return None
        return (self.prompt_tokens * cfg.price_in + self.completion_tokens * cfg.price_out) / 1e6

    def to_dict(self) -> dict:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens}


class ChatModel(Protocol):
    usage: UsageStats

    def chat(
        self, messages: list[dict], tools: list[dict] | None = None, extra_body: dict | None = None
    ) -> LLMResponse: ...


def _is_timeout(e: Exception) -> bool:
    return "Timeout" in type(e).__name__


def _reasoning_of(obj: Any) -> str | None:
    return getattr(obj, "reasoning_content", None) or (getattr(obj, "model_extra", None) or {}).get(
        "reasoning_content"
    )


class LLMClient:
    def __init__(self, cfg: LLMConfig | None = None, http_client: Any = None):
        from openai import OpenAI

        self.cfg = cfg or LLMConfig()
        api_key = os.environ.get(self.cfg.api_key_env) or "EMPTY"  # 本地 vLLM 不需要 key
        self._client = OpenAI(
            api_key=api_key, base_url=self.cfg.base_url, timeout=self.cfg.timeout, max_retries=0, http_client=http_client
        )
        self.usage = UsageStats()

    def chat(
        self, messages: list[dict], tools: list[dict] | None = None, extra_body: dict | None = None
    ) -> LLMResponse:
        """extra_body 只对这一次调用生效，覆盖 cfg.extra_body 里的同名键。"""
        kwargs: dict[str, Any] = dict(
            model=self.cfg.model,
            messages=messages,
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens,
        )
        if tools:
            kwargs["tools"] = tools
        merged = {**self.cfg.extra_body, **(extra_body or {})}
        if merged:
            kwargs["extra_body"] = merged
        timeouts = 0
        for attempt in range(self.cfg.max_retries + 1):
            try:
                r = self._create_stream(kwargs) if self.cfg.stream else self._create(kwargs)
                break
            except Exception as e:
                timeouts += _is_timeout(e)
                if (
                    attempt == self.cfg.max_retries
                    or not _retryable(e)
                    or timeouts > self.cfg.max_timeout_retries
                ):
                    raise
                time.sleep(min(60, 2 * 2**attempt) * (0.5 + random.random()))  # 指数退避 + 抖动
        self.usage.add(r)
        return r

    def _create(self, kwargs: dict) -> LLMResponse:
        resp = self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message
        calls = [ToolCall(c.id, c.function.name, c.function.arguments or "{}") for c in (msg.tool_calls or [])]
        return LLMResponse(
            content=msg.content,
            tool_calls=calls,
            finish_reason=choice.finish_reason,
            prompt_tokens=getattr(resp.usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(resp.usage, "completion_tokens", 0) or 0,
            reasoning=_reasoning_of(msg),
        )

    def _create_stream(self, kwargs: dict) -> LLMResponse:
        stream = self._client.chat.completions.create(**kwargs, stream=True, stream_options={"include_usage": True})
        content: list[str] = []
        reasoning: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        finish = None
        usage = None
        for chunk in stream:
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            if not chunk.choices:
                continue
            ch = chunk.choices[0]
            d = ch.delta
            if d.content:
                content.append(d.content)
            rc = _reasoning_of(d)
            if rc:
                reasoning.append(rc)
            for tc in d.tool_calls or []:
                slot = calls.setdefault(tc.index or 0, {"id": "", "name": "", "args": ""})
                if tc.id:
                    slot["id"] = tc.id
                if tc.function and tc.function.name and not slot["name"]:
                    slot["name"] = tc.function.name  # 有的服务每个分片都重复带 name，只取第一次
                if tc.function and tc.function.arguments:
                    slot["args"] += tc.function.arguments
            if ch.finish_reason:
                finish = ch.finish_reason
        return LLMResponse(
            content="".join(content) or None,
            tool_calls=[
                ToolCall(c["id"] or f"call_{i}", c["name"], c["args"] or "{}") for i, c in sorted(calls.items())
            ],
            finish_reason=finish,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            reasoning="".join(reasoning) or None,
        )

