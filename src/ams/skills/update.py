"""Skill 更新维护（说明书 §6.3、§6.6）。

三个触发来源（§6.3）：源记忆变更、一致性校验漂移、用户手动。更新流程统一：

    重新生成草稿（保留原 name）→ semver 递增 → 作用域分流
      ├ 项目级 → 直接覆盖 + 追加 CHANGELOG
      └ 全局   → 破坏性更新走审批；非破坏性更新自动应用 + 记 CHANGELOG + last_reviewed_at

破坏性与非破坏性的界线（§6.3）：
- **破坏性**：步骤数量变化、新增/删除步骤、命令变更 → 全局 Skill 必须重新审批；
- **非破坏性**：描述、tags、notes 的微调 → 自动应用，``approved_at`` 保持不变。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal, Mapping

from ams import frontmatter
from ams.clock import utc_now_iso
from ams.config import Config
from ams.errors import LLMUnavailableError, SchemaValidationError
from ams.llm.provider import SideLLM, call_side_llm, parse_json_payload
from ams.locking import skill_lock
from ams.skills.model import (
    SkillDraft,
    SkillFields,
    is_destructive,
    parse_body,
    render_body,
)
from ams.skills.paths import atomic_write, global_skill_dir, project_skill_dir
from ams.skills.pending import ApprovalCallback, ApprovalStore
from ams.skills.render import SkillDocument, parse_skill, render_skill
from ams.storage.db import Database

UpdateTrigger = Literal["source_changed", "consistency_check", "manual"]
TRIGGERS: tuple[str, ...] = ("source_changed", "consistency_check", "manual")

SKILL_UPDATE_SYSTEM = """你是 Agent 记忆系统的 Skill 更新器。只输出 JSON。

给定当前 Skill 与它来源的程序性记忆，生成更新后的内容：
- name 必须保持原样，不得改名；
- steps 必须是可执行的有序步骤，命令用反引号包裹；
- 若源记忆已经改变做法，跟随源记忆，不要保留过时命令；
- 只在确有变化时修改；没有变化就原样返回 steps。

输出格式（严格）：
{"description": "一句话说明", "steps": ["..."], "notes": ["..."], "tags": ["..."],
 "change_summary": "步骤 3 从 kubectl apply -f 改为 kubectl apply -k"}"""

_SEMVER = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


@dataclass(frozen=True, slots=True)
class UpdateOutcome:
    status: Literal["applied", "pending", "skipped"]
    skill_name: str
    scope_level: str
    version: str | None = None
    skill_path: Path | None = None
    approval_id: str | None = None
    destructive: bool = False
    reason: str | None = None


class SkillUpdater:
    def __init__(
        self,
        db: Database,
        config: Config,
        side_llm: SideLLM,
        approvals: ApprovalStore | None = None,
        callback: ApprovalCallback | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self.side_llm = side_llm
        self.approvals = approvals or ApprovalStore(config, db)
        self.callback = callback

    # ------------------------------------------------------------ §10.4

    def update_skill(
        self,
        skill_name: str,
        scope_level: str,
        trigger: UpdateTrigger = "manual",
        project_root: str | Path | None = None,
    ) -> UpdateOutcome:
        if trigger not in TRIGGERS:
            raise SchemaValidationError("未知的更新触发来源", trigger=trigger)
        path = self._locate(skill_name, scope_level, project_root)
        with skill_lock(path.parent):  # §6.7：同一 Skill 的并发更新串行化
            return self._update_locked(skill_name, scope_level, path, trigger)

    def _update_locked(
        self, skill_name: str, scope_level: str, path: Path, trigger: UpdateTrigger
    ) -> UpdateOutcome:
        document = parse_skill(path.read_text(encoding="utf-8"), path=path)

        sources = self._source_context(document.fields.source_memory_ids)
        if not sources:
            return UpdateOutcome(
                status="skipped",
                skill_name=document.fields.name,
                scope_level=document.fields.scope_level,
                reason="no_source_memories",
            )

        try:
            draft, change_summary = self._regenerate(document, sources)
        except (LLMUnavailableError, SchemaValidationError) as exc:
            return UpdateOutcome(
                status="skipped",
                skill_name=document.fields.name,
                scope_level=document.fields.scope_level,
                reason=f"draft_failed: {exc}",
            )

        destructive = is_destructive(document.body, parse_body(draft.render_body()))
        version = bump_version(document.fields.version, destructive=destructive)

        if document.fields.scope_level == "global" and destructive:
            return self._enter_approval(document, draft, version, change_summary, trigger)

        return self._apply(
            path,
            document,
            draft,
            version,
            destructive=destructive,
            change_summary=change_summary,
            trigger=trigger,
        )
    # ------------------------------------------------------------ 应用

    def _apply(
        self,
        path: Path,
        document: SkillDocument,
        draft: SkillDraft,
        version: str,
        *,
        destructive: bool,
        change_summary: str,
        trigger: UpdateTrigger,
    ) -> UpdateOutcome:
        fields = SkillFields(
            name=document.fields.name,
            description=draft.description,
            version=version,
            status=document.fields.status if document.fields.status != "deprecated" else "deprecated",
            scope_level=document.fields.scope_level,
            source_memory_ids=document.fields.source_memory_ids,
            # 非破坏性更新保留原审批时间（§6.3），只刷新复核时间
            approved_by=document.fields.approved_by,
            approved_at=document.fields.approved_at,
            last_reviewed_at=utc_now_iso() if document.fields.scope_level == "global" else None,
            tags=draft.tags or document.fields.tags,
            changelog=document.fields.changelog,
            created_at=document.fields.created_at,
            updated_at=utc_now_iso()[:10],
        )
        atomic_write(path, render_skill(draft, fields))
        self._append_changelog(path.parent, document, version, change_summary, trigger)
        return UpdateOutcome(
            status="applied",
            skill_name=document.fields.name,
            scope_level=document.fields.scope_level,
            version=version,
            skill_path=path,
            destructive=destructive,
        )

    def _enter_approval(
        self,
        document: SkillDocument,
        draft: SkillDraft,
        version: str,
        change_summary: str,
        trigger: UpdateTrigger,
    ) -> UpdateOutcome:
        global_draft = SkillDraft(
            name=document.fields.name,
            description=draft.description,
            steps=draft.steps,
            notes=draft.notes,
            tags=draft.tags,
            scope_level="global",
            source_memory_ids=document.fields.source_memory_ids,
            version=version,
            task_type=draft.task_type,
        )
        request, reused = self.approvals.create(
            global_draft, trigger_reason=f"update:{trigger}; {change_summary}"
        )
        if self.callback is not None:
            try:
                self.callback.request_approval(request)
            except Exception:  # 回调失败不影响草稿保存
                pass
        return UpdateOutcome(
            status="pending",
            skill_name=document.fields.name,
            scope_level="global",
            version=version,
            approval_id=request.approval_id,
            destructive=True,
            reason="reused_pending_draft" if reused else None,
        )

    # ------------------------------------------------------------ 草稿

    def _regenerate(self, document: SkillDocument, sources: list[Mapping[str, Any]]) -> tuple[SkillDraft, str]:
        lines = [
            f"Skill 名称：{document.fields.name}",
            f"当前描述：{document.fields.description}",
            f"当前版本：{document.fields.version}",
            "当前步骤：",
        ]
        for index, step in enumerate(document.body.steps, start=1):
            lines.append(f"{index}. {step}")
        if document.body.notes:
            lines.append("当前 Notes：")
            lines.extend(f"- {note}" for note in document.body.notes)
        lines.append("源记忆：")
        for row in sources:
            lines.append(f"- {row['data']}")

        payload = call_side_llm(
            self.side_llm,
            system=SKILL_UPDATE_SYSTEM,
            user="\n".join(lines),
            timeout_ms=self.config.side_llm_timeout_ms,
            purpose="Skill 更新草稿生成",
        )
        if isinstance(payload, str):
            payload = parse_json_payload(payload, purpose="Skill 更新草稿生成")
        summary = "内容更新"
        if isinstance(payload, Mapping):
            summary = str(payload.get("change_summary") or summary)
        return build_update_draft(payload, document), summary

    def _source_context(self, source_ids: tuple[str, ...]) -> list[Mapping[str, Any]]:
        if not source_ids:
            return []
        placeholders = ", ".join("?" for _ in source_ids)
        return list(
            self.db.query(
                f"SELECT id, data, steps_json FROM memories WHERE id IN ({placeholders})",
                tuple(source_ids),
            )
        )

    def _scope_of(self, path: Path) -> str:
        return "global" if path.parent.parent.name == "skills" and ".agents" not in str(path.parent.parent.parent) else ("project" if ".agents" in str(path) else "global")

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

    def _append_changelog(
        self,
        directory: Path,
        document: SkillDocument,
        version: str,
        change_summary: str,
        trigger: UpdateTrigger,
    ) -> None:
        """CHANGELOG 只在已存在时维护（§6.6），且只记已落盘的变更。"""
        changelog = document.fields.changelog or "CHANGELOG.md"
        path = directory / changelog
        if not path.is_file():
            return
        entry = (
            f"## [{version}] - {date.today().isoformat()}\n"
            "### Changed\n"
            f"- {change_summary}\n"
            "### Reason\n"
            f"- {trigger}\n\n"
        )
        existing = path.read_text(encoding="utf-8")
        atomic_write(path, existing.rstrip() + "\n\n" + entry)


# ------------------------------------------------------------------ 版本与草稿

def bump_version(version: str, *, destructive: bool) -> str:
    """步骤变更 = minor，微调 = patch（§6.6）；版本号非法时从 1.0.0 起算。"""
    match = _SEMVER.match(version.strip())
    if match is None:
        return "1.0.0"
    major, minor, patch = (int(part) for part in match.groups())
    if destructive:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def build_update_draft(payload: Any, document: SkillDocument) -> SkillDraft:
    if not isinstance(payload, Mapping):
        raise SchemaValidationError("更新草稿必须是对象", got=type(payload).__name__)
    raw_steps = payload.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise SchemaValidationError("更新草稿必须包含非空 steps")
    steps = tuple(" ".join(str(step).split()) for step in raw_steps)
    if any(not step for step in steps):
        raise SchemaValidationError("更新草稿存在空步骤")
    notes = tuple(str(note).strip() for note in (payload.get("notes") or ()) if str(note).strip())
    tags = tuple(str(tag).strip() for tag in (payload.get("tags") or ()) if str(tag).strip())

    draft = SkillDraft(
        name=document.fields.name,  # 更新不得改名
        description=str(payload.get("description") or document.fields.description).strip(),
        steps=steps,
        notes=notes,
        tags=tags or document.fields.tags,
        scope_level=document.fields.scope_level,
        source_memory_ids=document.fields.source_memory_ids,
        version=document.fields.version,
    )
    parse_body(render_body(draft.steps, draft.notes))
    return draft
