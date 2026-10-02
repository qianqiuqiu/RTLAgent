from .base import Tool, ToolContext, ToolError, ToolRegistry, ToolResult
from .eda import EDA_TOOLS
from .fs import FS_TOOLS


def default_registry() -> ToolRegistry:
    return ToolRegistry(FS_TOOLS + EDA_TOOLS)


__all__ = ["Tool", "ToolContext", "ToolError", "ToolRegistry", "ToolResult", "default_registry"]
