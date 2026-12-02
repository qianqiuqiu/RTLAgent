"""工具注册与调度。"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..env import RTLEnv, StepResult
from ..tasks import Task


@dataclass
class ToolContext:
    workspace: Path
    task: Task
    env: RTLEnv
    submitted: StepResult | None = None
    verified_code: str | None = None  # 最后一次自测仿真通过时的 TopModule.sv 内容
    extra: dict[str, Any] = field(default_factory=dict)

    def resolve(self, path: str) -> Path:
        """把相对路径限制在工作目录内，防止 agent 读写任意文件。"""
        p = (self.workspace / path).resolve()
        if not p.is_relative_to(self.workspace.resolve()):
            raise ToolError(f"path '{path}' escapes the workspace")
        return p


class ToolError(Exception):
    """可预期的工具错误：消息直接返回给模型，让它自己修正。"""


@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    terminal: bool = False          # True 表示本轮结束（submit）
    data: dict | None = None        # 结构化结果，写入轨迹但不发给模型


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., ToolResult | str]

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.register(t)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    def call(self, ctx: ToolContext, name: str, arguments: str) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(f"unknown tool '{name}'. available: {self.names()}", is_error=True)
        try:
            args = json.loads(arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except ValueError as e:
            return ToolResult(f"invalid JSON arguments for {name}: {e}", is_error=True)
        params = inspect.signature(tool.fn).parameters
        unknown = [k for k in args if k not in params]
        if unknown:
            return ToolResult(f"unknown argument(s) {unknown} for {name}", is_error=True)
        try:
            out = tool.fn(ctx, **args)
        except ToolError as e:
            return ToolResult(str(e), is_error=True)
        except TypeError as e:
            return ToolResult(f"bad arguments for {name}: {e}", is_error=True)
        except Exception as e:  # 工具崩溃不能拖垮 agent
            return ToolResult(f"{name} crashed: {type(e).__name__}: {e}", is_error=True)
        return out if isinstance(out, ToolResult) else ToolResult(str(out))
