"""YAML frontmatter 解析（说明书 §4.3、§4.4）。

规则文件与 SKILL.md 共用一套解析：以 ``---`` 开头、第二段 ``---`` 结束，中间是 YAML。
解析失败不抛给上层调用栈深处，而是抛本模块的 ``FrontmatterError``——
单个坏文件不该让整条检索或维护流程崩掉，调用方决定是记录还是跳过。
"""

from __future__ import annotations

from typing import Any

import yaml


class FrontmatterError(ValueError):
    """frontmatter 缺失或不是合法 YAML。"""


def parse(text: str) -> tuple[dict[str, Any], str]:
    """返回 ``(frontmatter, body)``；无 frontmatter 时抛 FrontmatterError。"""
    if not text.startswith("---"):
        raise FrontmatterError("文件缺少 frontmatter（首行必须是 ---）")
    lines = text.splitlines()
    closing = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            closing = index
            break
    if closing is None:
        raise FrontmatterError("frontmatter 未闭合（缺少结束的 ---）")

    raw = "\n".join(lines[1:closing])
    try:
        data = yaml.safe_load(raw) or {}
    except yaml.YAMLError as exc:
        raise FrontmatterError(f"frontmatter 不是合法 YAML：{exc}") from exc
    if not isinstance(data, dict):
        raise FrontmatterError("frontmatter 顶层必须是映射")
    body = "\n".join(lines[closing + 1 :]).strip()
    return data, body


def render(data: dict[str, Any], body: str) -> str:
    """把映射渲染回 ``---`` 包围的 frontmatter + 正文，保持字段顺序。"""
    lines = ["---"]
    for key, value in data.items():
        lines.append(f"{key}: {_scalar(value)}")
    lines.append("---")
    lines.append("")
    return "\n".join(lines) + "\n" + body.strip() + "\n"


def _scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(str(item) for item in value) + "]"
    return str(value)
