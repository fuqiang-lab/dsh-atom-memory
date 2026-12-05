"""Skill 数据模型与正文格式契约（说明书 §4.4、组 E 裁决 E4）。

正文是**硬契约**，固化时校验，不合格拒绝落盘：

    ## Steps

    1. ...
    2. ...

    ## Notes

    - ...

- ``## Steps`` 与 ``## Notes`` 必须存在，顺序固定；
- Steps 是有序列表，编号从 1 连续不跳号；
- Notes 可空，但标题必须存在。

破坏性更新判定基于解析后的 Steps 数组（§6.3），因此解析结果必须是结构化的，
不能在需要时再拿正则去凑。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ams.errors import SchemaValidationError

SKILL_STATUSES: tuple[str, ...] = ("draft", "pending_approval", "active", "deprecated")
SKILL_SCOPE_LEVELS: tuple[str, ...] = ("global", "project")

STEPS_HEADING = "## Steps"
NOTES_HEADING = "## Notes"

_STEP_LINE = re.compile(r"^(\d+)\.\s+(.*\S)\s*$")
_NOTE_LINE = re.compile(r"^[-*]\s+(.*\S)\s*$")


@dataclass(frozen=True, slots=True)
class SkillDraft:
    """旁路 LLM 生成、尚未落盘的 Skill 草稿。"""

    name: str
    description: str
    steps: tuple[str, ...]
    notes: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    scope_level: str = "global"
    source_memory_ids: tuple[str, ...] = ()
    version: str = "1.0.0"
    task_type: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise SchemaValidationError("Skill name 不得为空")
        if self.scope_level not in SKILL_SCOPE_LEVELS:
            raise SchemaValidationError(
                "scope_level 必须是 global/project", value=self.scope_level
            )
        if not self.steps:
            raise SchemaValidationError("Skill 草稿至少需要一个步骤", name=self.name)

    def render_body(self) -> str:
        return render_body(self.steps, self.notes)

    @property
    def summary(self) -> str:
        return f"{self.description}（{len(self.steps)} 步）"

    @property
    def steps_preview(self) -> tuple[str, ...]:
        return tuple(f"{index}. {step}" for index, step in enumerate(self.steps, start=1))


def render_body(steps: tuple[str, ...], notes: tuple[str, ...]) -> str:
    """按 §4.4 的正文契约渲染 Steps / Notes。"""
    lines = [STEPS_HEADING, ""]
    lines.extend(f"{index}. {step}" for index, step in enumerate(steps, start=1))
    lines.extend(["", NOTES_HEADING, ""])
    lines.extend(f"- {note}" for note in notes)
    return "\n".join(lines).rstrip() + "\n"


@dataclass(frozen=True, slots=True)
class SkillBody:
    steps: tuple[str, ...]
    notes: tuple[str, ...]


def parse_body(body: str) -> SkillBody:
    """按契约解析正文；不符即抛 SchemaValidationError（§4.4）。"""
    lines = [line.rstrip() for line in body.splitlines()]
    notes_index = _index_of(lines, NOTES_HEADING)
    steps_index = _index_of(lines, STEPS_HEADING)

    if steps_index is None:
        raise SchemaValidationError(f"正文缺少 {STEPS_HEADING} 标题")
    if notes_index is None:
        raise SchemaValidationError(f"正文缺少 {NOTES_HEADING} 标题（可为空但标题必须存在）")
    if notes_index < steps_index:
        raise SchemaValidationError(f"{STEPS_HEADING} 必须在 {NOTES_HEADING} 之前")

    steps = _parse_steps(lines[steps_index + 1 : notes_index])
    notes = _parse_notes(lines[notes_index + 1 :])
    return SkillBody(steps=steps, notes=notes)


def _index_of(lines: list[str], heading: str) -> int | None:
    for index, line in enumerate(lines):
        if line.strip() == heading:
            return index
    return None


def _parse_steps(block: list[str]) -> tuple[str, ...]:
    steps: list[str] = []
    for line in block:
        stripped = line.strip()
        if not stripped:
            continue
        match = _STEP_LINE.match(stripped)
        if match is None:
            raise SchemaValidationError(f"Steps 只允许有序列表，收到：{stripped!r}")
        expected = len(steps) + 1
        number = int(match.group(1))
        if number != expected:
            raise SchemaValidationError(
                f"Steps 编号必须从 1 连续，期望 {expected}，收到 {number}"
            )
        steps.append(match.group(2))
    if not steps:
        raise SchemaValidationError("Steps 不得为空")
    return tuple(steps)


def _parse_notes(block: list[str]) -> tuple[str, ...]:
    notes: list[str] = []
    for line in block:
        stripped = line.strip()
        if not stripped:
            continue
        match = _NOTE_LINE.match(stripped)
        if match is None:
            raise SchemaValidationError(f"Notes 只允许无序列表，收到：{stripped!r}")
        notes.append(match.group(1))
    return tuple(notes)


def is_destructive(previous: SkillBody | None, current: SkillBody) -> bool:
    """§6.3 破坏性判定：步骤数量变化或命令/步骤内容变更（忽略描述性微调）。"""
    if previous is None:
        return True
    return previous.steps != current.steps


@dataclass(frozen=True, slots=True)
class SkillFields:
    """SKILL.md frontmatter 的规范形状（§4.4 字段约束）。"""

    name: str
    description: str
    version: str
    status: str
    scope_level: str
    source_memory_ids: tuple[str, ...] = field(default_factory=tuple)
    approved_by: str | None = None
    approved_at: str | None = None
    last_reviewed_at: str | None = None
    tags: tuple[str, ...] = ()
    changelog: str | None = None
    created_at: str | None = None
    updated_at: str | None = None

    def to_mapping(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "status": self.status,
            "scope_level": self.scope_level,
            "approved_by": self.approved_by,
            "approved_at": self.approved_at,
            "last_reviewed_at": self.last_reviewed_at,
            "tags": list(self.tags),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "source_memory_ids": list(self.source_memory_ids),
            "changelog": self.changelog,
        }


def validate_global_activation(fields: SkillFields) -> None:
    """§4.4 / §11 #13：全局 Skill **以 active 状态**落盘时 approved_by 与 approved_at 必须非空。

    只拦 ``status=active``：``pending_approval`` 的草稿本来就要不带审批人地待在
    ``.pending/``，对它设同样的门禁会把审批流程本身堵死。
    """
    from ams.errors import ApprovalRequiredError

    if fields.scope_level != "global" or fields.status != "active":
        return
    if not (fields.approved_by or "").strip():
        raise ApprovalRequiredError(
            "全局 Skill 缺少 approved_by，审批门禁拒绝落盘", skill=fields.name
        )
    if not (fields.approved_at or "").strip():
        raise ApprovalRequiredError(
            "全局 Skill 缺少 approved_at，审批门禁拒绝落盘", skill=fields.name
        )
