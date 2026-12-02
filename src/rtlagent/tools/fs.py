"""文件工具。"""

from __future__ import annotations

import re

from .base import Tool, ToolContext, ToolError, ToolResult


def read_file(ctx: ToolContext, path: str, offset: int = 1, limit: int = 400) -> str:
    p = ctx.resolve(path)
    if not p.is_file():
        raise ToolError(f"file not found: {path}")
    lines = p.read_text(errors="replace").splitlines()
    chunk = lines[offset - 1 : offset - 1 + limit]
    body = "\n".join(f"{i:4d}  {ln}" for i, ln in enumerate(chunk, start=offset))
    more = f"\n... ({len(lines) - offset + 1 - len(chunk)} more lines)" if offset - 1 + limit < len(lines) else ""
    return body + more


def write_file(ctx: ToolContext, path: str, content: str) -> ToolResult:
    p = ctx.resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    existed = p.exists()
    p.write_text(content)
    n = content.count("\n") + 1
    return ToolResult(f"{'overwrote' if existed else 'created'} {path} ({n} lines)", data={"path": path, "content": content})


def edit_file(ctx: ToolContext, path: str, old: str, new: str) -> ToolResult:
    p = ctx.resolve(path)
    if not p.is_file():
        raise ToolError(f"file not found: {path}")
    text = p.read_text()
    count = text.count(old)
    if count == 0:
        # 模型常把缩进/换行抄错（一条轨迹 19 次 edit 失败 11 次，devlog #14）：忽略空白差异，唯一匹配时照样替换
        tokens = old.split()
        hits = list(re.finditer(r"\s+".join(map(re.escape, tokens)), text)) if tokens else []
        if len(hits) != 1:
            raise ToolError("`old` not found in file (even ignoring whitespace); read the file and copy the exact text, "
                            "or rewrite the file with write_file")
        m = hits[0]
        p.write_text(text[: m.start()] + new + text[m.end():])
        return ToolResult(f"edited {path} (matched ignoring whitespace differences)",
                          data={"path": path, "old": m.group(0), "new": new, "fuzzy": True})
    if count > 1:
        raise ToolError(f"`old` matches {count} places; include more surrounding context to make it unique")
    p.write_text(text.replace(old, new, 1))
    return ToolResult(f"edited {path}", data={"path": path, "old": old, "new": new})


def list_files(ctx: ToolContext) -> str:
    files = sorted(
        str(f.relative_to(ctx.workspace)) for f in ctx.workspace.rglob("*") if f.is_file() and not f.name.startswith(".")
        and ".sim" not in f.parts
    )
    return "\n".join(files) or "(empty)"


FS_TOOLS = [
    Tool(
        "read_file",
        "Read a file in the workspace with line numbers.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "offset": {"type": "integer", "description": "1-based start line", "default": 1},
                "limit": {"type": "integer", "default": 400},
            },
            "required": ["path"],
        },
        read_file,
    ),
    Tool(
        "write_file",
        "Create or overwrite a file in the workspace.",
        {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
        write_file,
    ),
    Tool(
        "edit_file",
        "Replace one exact, unique occurrence of `old` with `new` in a file. Prefer this over rewriting the whole file for small fixes.",
        {
            "type": "object",
            "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
            "required": ["path", "old", "new"],
        },
        edit_file,
    ),
    Tool("list_files", "List files in the workspace.", {"type": "object", "properties": {}}, list_files),
]
