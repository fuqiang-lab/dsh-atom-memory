"""Skill 生命周期：模型、渲染、审批暂存区、固化。"""

from ams.skills.model import (
    SKILL_SCOPE_LEVELS,
    SKILL_STATUSES,
    SkillBody,
    SkillDraft,
    SkillFields,
    is_destructive,
    parse_body,
    render_body,
)
from ams.skills.paths import global_skill_dir, pending_root, project_skill_dir, skills_root
from ams.skills.pending import (
    APPROVAL_STATUSES,
    ApprovalRequest,
    ApprovalStore,
)
from ams.skills.render import SkillDocument, parse_skill, read_skill, render_skill
from ams.skills.solidify import (
    ApprovalCallback,
    SkillSolidifier,
    SolidifyOutcome,
    build_draft,
)

__all__ = [
    "APPROVAL_STATUSES",
    "ApprovalCallback",
    "ApprovalRequest",
    "ApprovalStore",
    "SKILL_SCOPE_LEVELS",
    "SKILL_STATUSES",
    "SkillBody",
    "SkillDocument",
    "SkillDraft",
    "SkillFields",
    "SkillSolidifier",
    "SolidifyOutcome",
    "build_draft",
    "global_skill_dir",
    "is_destructive",
    "parse_body",
    "parse_skill",
    "pending_root",
    "project_skill_dir",
    "read_skill",
    "render_body",
    "render_skill",
    "skills_root",
]
