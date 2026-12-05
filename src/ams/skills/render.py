"""SKILL.md 的渲染与解析（说明书 §4.4）。

渲染走唯一入口 ``render_skill``，落盘前的门禁也在这一层做：全局 Skill 没有
``approved_by`` / ``approved_at`` 一律抛 ``ApprovalRequiredError``（§11 #13）。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from ams import frontmatter
from ams.errors import SchemaValidationError
from ams.skills.model import (
    SKILL_SCOPE_LEVELS,
    SKILL_STATUSES,
    SkillBody,
    SkillDraft,
    SkillFields,
    parse_body,
    validate_global_activation,
)

REQUIRED_FIELDS = ("name", "description", "version", "status", "scope_level", "source_memory_ids")


@dataclass(frozen=True, slots=True)
class SkillDocument:
    fields: SkillFields
    body: SkillBody
    path: Path | None = None

    @property
    def steps(self) -> tuple[str, ...]:
        return self.body.steps


def render_skill(draft: SkillDraft, fields: SkillFields) -> str:
    """渲染成 SKILL.md 文本，并在返回前执行审批门禁。"""
    if fields.name != draft.name:
        raise SchemaValidationError(
            "frontmatter name 与草稿 name 不一致", draft=draft.name, fields=fields.name
        )
    if fields.scope_level not in SKILL_SCOPE_LEVELS:
        raise SchemaValidationError("scope_level 非法", value=fields.scope_level)
    if fields.status not in SKILL_STATUSES:
        raise SchemaValidationError("status 非法", value=fields.status)
    validate_global_activation(fields)
    return frontmatter.render(fields.to_mapping(), draft.render_body())


def parse_skill(text: str, path: Path | None = None) -> SkillDocument:
    data, body = frontmatter.parse(text)
    # 空数组不算缺字段：源记忆被删光的 Skill 仍要能解析出来，
    # 由一致性校验判"源全部失效 → deprecated"，而不是判 frontmatter 非法。
    missing = [name for name in REQUIRED_FIELDS if data.get(name) in (None, "")]
    if missing:
        raise SchemaValidationError(
            "SKILL.md frontmatter 缺必填字段", missing=missing, path=str(path)
        )
    scope_level = str(data["scope_level"]).strip()
    status = str(data["status"]).strip()
    if scope_level not in SKILL_SCOPE_LEVELS:
        raise SchemaValidationError("scope_level 非法", value=scope_level)
    if status not in SKILL_STATUSES:
        raise SchemaValidationError("status 非法", value=status)

    fields = SkillFields(
        name=str(data["name"]).strip(),
        description=str(data["description"]).strip(),
        version=str(data["version"]).strip(),
        status=status,
        scope_level=scope_level,
        source_memory_ids=tuple(str(item) for item in (data.get("source_memory_ids") or ())),
        approved_by=_opt(data.get("approved_by")),
        approved_at=_opt(data.get("approved_at")),
        last_reviewed_at=_opt(data.get("last_reviewed_at")),
        tags=tuple(str(item) for item in (data.get("tags") or ())),
        changelog=_opt(data.get("changelog")),
        created_at=_opt(data.get("created_at")),
        updated_at=_opt(data.get("updated_at")),
    )
    return SkillDocument(fields=fields, body=parse_body(body), path=path)


def read_skill(path: Path) -> SkillDocument:
    return parse_skill(path.read_text(encoding="utf-8"), path=path)


def _opt(value: Any) -> str | None:
    """frontmatter 里的时间会被 YAML 解析成 datetime，统一折回 ISO8601 文本。"""
    if value is None:
        return None
    if isinstance(value, datetime):
        moment = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    return text or None
