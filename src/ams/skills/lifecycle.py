"""Skill 废弃、删除、恢复（说明书 §6.4、§6.1、§10.4）。

- **废弃**：``status=deprecated``，文件保留，Agent 发现机制应跳过；
- **物理删除**：必须 ``confirm=True``，删除整个 ``{skill_name}/`` 目录；
  记忆系统**不自动**物理删除任何 Skill（§6.4 约束）；
- **恢复**：项目级直接恢复 ``active``；全局恢复后重新进入 ``pending_approval``（§6.1）。
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ams import frontmatter
from ams.clock import utc_now_iso
from ams.config import Config
from ams.errors import SchemaValidationError
from ams.skills.model import SkillDraft, SkillFields, render_body
from ams.skills.paths import atomic_write, global_skill_dir, project_skill_dir
from ams.locking import skill_lock
from ams.skills.pending import ApprovalCallback, ApprovalStore
from ams.skills.render import parse_skill
from ams.storage.db import Database

LifecycleAction = Literal["deprecated", "deleted", "restored", "pending_approval"]


@dataclass(frozen=True, slots=True)
class LifecycleOutcome:
    action: LifecycleAction
    skill_name: str
    scope_level: str
    path: Path | None = None
    approval_id: str | None = None
    reason: str | None = None


class SkillLifecycle:
    def __init__(
        self,
        db: Database,
        config: Config,
        approvals: ApprovalStore | None = None,
        callback: ApprovalCallback | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self.approvals = approvals or ApprovalStore(config, db)
        self.callback = callback

    # ------------------------------------------------------------ 废弃

    def deprecate_skill(
        self,
        skill_name: str,
        scope_level: str,
        reason: str | None = None,
        project_root: str | Path | None = None,
    ) -> LifecycleOutcome:
        path = self._locate(skill_name, scope_level, project_root)
        with skill_lock(path.parent):  # §6.7
            document = parse_skill(path.read_text(encoding="utf-8"), path=path)
            fields: SkillFields = _with_status(document.fields, "deprecated")
            atomic_write(
                path,
                frontmatter.render(fields.to_mapping(), render_body(document.body.steps, document.body.notes)),
            )
        return LifecycleOutcome(
            action="deprecated",
            skill_name=document.fields.name,
            scope_level=scope_level,
            path=path,
            reason=reason,
        )

    # ------------------------------------------------------------ 删除

    def delete_skill(
        self,
        skill_name: str,
        scope_level: str,
        confirm: bool = False,
        project_root: str | Path | None = None,
    ) -> LifecycleOutcome:
        if confirm is not True:
            raise SchemaValidationError(
                "物理删除必须显式确认（confirm=True）", skill=skill_name, scope_level=scope_level
            )
        path = self._locate(skill_name, scope_level, project_root)
        with skill_lock(path.parent):  # §6.7
            shutil.rmtree(path.parent, ignore_errors=False)
        return LifecycleOutcome(
            action="deleted",
            skill_name=skill_name,
            scope_level=scope_level,
            path=path.parent,
        )

    # ------------------------------------------------------------ 恢复

    def restore_skill(
        self,
        skill_name: str,
        scope_level: str,
        project_root: str | Path | None = None,
    ) -> LifecycleOutcome:
        path = self._locate(skill_name, scope_level, project_root)
        with skill_lock(path.parent):  # §6.7
            return self._restore_locked(path, scope_level)

    def _restore_locked(self, path: Path, scope_level: str) -> LifecycleOutcome:
        document = parse_skill(path.read_text(encoding="utf-8"), path=path)

        if scope_level == "project":
            fields = _with_status(document.fields, "active")
            atomic_write(
                path,
                frontmatter.render(fields.to_mapping(), render_body(document.body.steps, document.body.notes)),
            )
            return LifecycleOutcome(
                action="restored",
                skill_name=document.fields.name,
                scope_level="project",
                path=path,
            )

        draft = SkillDraft(
            name=document.fields.name,
            description=document.fields.description,
            steps=document.body.steps,
            notes=document.body.notes,
            tags=document.fields.tags,
            scope_level="global",
            source_memory_ids=document.fields.source_memory_ids,
            version=document.fields.version,
        )
        request, reused = self.approvals.create(draft, trigger_reason="restore:deprecated→active")
        if self.callback is not None:
            try:
                self.callback.request_approval(request)
            except Exception:
                pass
        return LifecycleOutcome(
            action="pending_approval",
            skill_name=document.fields.name,
            scope_level="global",
            path=path,
            approval_id=request.approval_id,
            reason="reused_pending_draft" if reused else None,
        )

    # ------------------------------------------------------------ 内部

    def _locate(self, name: str, scope_level: str, project_root: str | Path | None) -> Path:
        if scope_level == "global":
            path = global_skill_dir(self.config, name) / "SKILL.md"
        elif scope_level == "project":
            if project_root is None:
                raise SchemaValidationError("项目级 Skill 需要 project_root", skill=name)
            path = project_skill_dir(project_root, name) / "SKILL.md"
        else:
            raise SchemaValidationError("scope_level 非法", value=scope_level)
        if not path.is_file():
            raise SchemaValidationError("Skill 不存在", skill=name, scope_level=scope_level, path=str(path))
        return path


def _with_status(fields: SkillFields, status: str) -> SkillFields:
    from dataclasses import replace

    return replace(fields, status=status, updated_at=utc_now_iso()[:10])
