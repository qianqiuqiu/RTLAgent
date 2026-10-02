"""OpenAI 兼容的 chat 客户端。

默认指向阿里云百炼 (DashScope) 兼容模式；把 base_url 换成本地 vLLM 即可评测后训练出来的模型，
agent 其余部分不用改。
"""

from __future__ import annotations

import os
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
    max_tokens: int = 4096
    timeout: float = 120
    max_retries: int = 3
    extra_body: dict[str, Any] = field(default_factory=dict)  # 例如 {"enable_thinking": False}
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

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse: ...


class LLMClient:
    def __init__(self, cfg: LLMConfig | None = None):
        from openai import OpenAI

        self.cfg = cfg or LLMConfig()
        api_key = os.environ.get(self.cfg.api_key_env) or "EMPTY"  # 本地 vLLM 不需要 key
        self._client = OpenAI(api_key=api_key, base_url=self.cfg.base_url, timeout=self.cfg.timeout, max_retries=0)
        self.usage = UsageStats()

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        kwargs: dict[str, Any] = dict(
            model=self.cfg.model,
            messages=messages,
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens,
        )
        if tools:
            kwargs["tools"] = tools
        if self.cfg.extra_body:
            kwargs["extra_body"] = self.cfg.extra_body
        last_err: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                break
            except Exception as e:  # 网络错误 / 限流：指数退避
                last_err = e
                if attempt == self.cfg.max_retries:
                    raise
                time.sleep(2**attempt)
        else:  # pragma: no cover
            raise RuntimeError(last_err)
        choice = resp.choices[0]
        msg = choice.message
        calls = [
            ToolCall(c.id, c.function.name, c.function.arguments or "{}") for c in (msg.tool_calls or [])
        ]
        r = LLMResponse(
            content=msg.content,
            tool_calls=calls,
            finish_reason=choice.finish_reason,
            prompt_tokens=getattr(resp.usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(resp.usage, "completion_tokens", 0) or 0,
        )
        self.usage.add(r)
        return r

