"""程序性记忆固化（说明书 §5.3、§6.1、§6.7、§10.1、组 C 裁决 C2）。

    procedural_memory
      ├ 触发条件：hit_count ≥ 阈值 且 success_count/hit_count ≥ 成功率 且 未固化
      ├ 旁路 LLM 评估：步骤完整、无已知反模式
      ├ 旁路 LLM 生成 SKILL.md 草稿（name/description/steps/notes/tags）
      ├ 正文契约校验（§4.4，不合格直接拒绝，不落盘）
      └ 作用域分流
          ├ 项目级 → {project}/.agents/skills/{name}/SKILL.md（status=active）
          └ 全局   → .pending/ 暂存区 + request_approval（**无绕过路径**）

审批门禁的硬约束：全局 Skill **不存在**绕过审批的写入路径，即使旁路 LLM 评估
高度自信也必须走暂存区。项目级同名 Skill 已存在时走更新分支，不重复创建全局草稿（§6.7）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol, runtime_checkable

from ams.clock import utc_now_iso
from ams.config import Config
from ams.errors import LLMUnavailableError, SchemaValidationError
from ams.llm.provider import SideLLM, call_side_llm, parse_json_payload
from ams.memories.store import MemoryRecord, MemoryStore
from ams.scope import Scope
from ams.skills.model import SkillDraft, SkillFields, parse_body
from ams.skills.paths import atomic_write, project_skill_dir
from ams.skills.pending import ApprovalRequest, ApprovalStore
from ams.skills.render import render_skill
from ams.storage.db import Database

SolidifyStatus = Literal["skipped", "active", "pending"]

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

PROCEDURAL_EVAL_SYSTEM = """你是 Agent 记忆系统的 Skill 固化评估器。只输出 JSON。

判断这条程序性记忆是否已具备固化为 Skill 的条件：
1. 步骤完整：每一步都有明确动作，命令可直接执行，不依赖未提供的上下文；
2. 无已知反模式：不包含破坏性且无回退的动作、不包含"看情况"这类不可执行步骤；
3. 顺序正确：步骤之间存在稳定先后关系。

输出格式（严格）：
{"ready": true, "reasons": []}

不满足时：{"ready": false, "reasons": ["第 3 步缺少回退方案"]}"""

SKILL_DRAFT_SYSTEM = """你是 Agent 记忆系统的 SKILL.md 生成器。只输出 JSON。

根据给定的程序性记忆生成 Skill 草稿：
- name：kebab-case 短标识，只含小写字母、数字、连字符
- description：一句话说明这个 Skill 做什么
- steps：有序步骤数组，每步一条可执行动作，命令用反引号包裹
- notes：可选的注意事项数组
- tags：2~5 个短标签

输出格式（严格）：
{"name": "deploy-k8s-app", "description": "Deploy a containerized app to Kubernetes",
 "steps": ["Build image: `docker build -t app:latest .`", "Apply manifest: `kubectl apply -f k8s/`"],
 "notes": ["Apply 后用 kubectl get pods 确认"], "tags": ["kubernetes", "deployment"]}"""


@runtime_checkable
class ApprovalCallback(Protocol):
    """§6.2：请求 Agent 运行时向用户呈现草稿并征询同意（传输方式由运行时决定）。"""

    def request_approval(self, request: ApprovalRequest) -> None:
        ...


@dataclass(frozen=True, slots=True)
class SolidifyOutcome:
    status: SolidifyStatus
    reason: str | None = None
    skill_path: Path | None = None
    approval_id: str | None = None
    scope_level: str | None = None
    reused_draft: bool = False


class SkillSolidifier:
    def __init__(
        self,
        db: Database,
        config: Config,
        side_llm: SideLLM,
        approvals: ApprovalStore | None = None,
        callback: ApprovalCallback | None = None,
        store: MemoryStore | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self.side_llm = side_llm
        self.store = store or MemoryStore(db, config)
        self.approvals = approvals or ApprovalStore(config, db)
        self.callback = callback

    # ------------------------------------------------------------ §10.1

    def solidify_procedural(
        self,
        memory_id: str,
        scope: Scope,
        project_root: str | Path | None = None,
    ) -> SolidifyOutcome:
        record = self.store.get(memory_id)
        if record is None:
            raise SchemaValidationError("程序性记忆不存在", memory_id=memory_id)
        if record.memory_type != "procedural_memory":
            raise SchemaValidationError(
                "只有 procedural_memory 可以固化", memory_type=record.memory_type
            )

        gate = self._trigger_gate(record)
        if gate is not None:
            return gate

        try:
            ready, reasons = self._evaluate(record)
        except (LLMUnavailableError, SchemaValidationError) as exc:
            return SolidifyOutcome(status="skipped", reason=f"evaluation_failed: {exc}")
        if not ready:
            return SolidifyOutcome(
                status="skipped", reason="evaluation_rejected: " + "; ".join(reasons)
            )

        try:
            draft = self._generate_draft(record)
        except (LLMUnavailableError, SchemaValidationError) as exc:
            return SolidifyOutcome(status="skipped", reason=f"draft_failed: {exc}")

        if scope.project_id and project_root is not None:
            return self._write_project_skill(draft, record, project_root)
        return self._enter_approval(draft, record)

    # ------------------------------------------------------------ §10.3 审批推进

    def resolve_approval(
        self,
        approval_id: str,
        decision: str,
        reason: str | None = None,
        *,
        approved_by: str = "user",
    ) -> ApprovalRequest:
        """§6.2 ``resolve_approval``：approved 后回写源记忆的 ``solidified``（§5.3 2b-4）。"""
        request = self.approvals.resolve(approval_id, decision, reason, approved_by=approved_by)  # type: ignore[arg-type]
        if decision == "approved":
            for memory_id in request.source_memory_ids:
                if self.store.exists(memory_id):
                    self.store.mark_solidified(memory_id)
        return request

    def check_approval(self, approval_id: str) -> ApprovalRequest:
        return self.approvals.check(approval_id)

    # ------------------------------------------------------------ 触发条件

    def _trigger_gate(self, record: MemoryRecord) -> SolidifyOutcome | None:
        if record.solidified:
            return SolidifyOutcome(status="skipped", reason="already_solidified")
        if record.hit_count < self.config.solidification_threshold:
            return SolidifyOutcome(
                status="skipped",
                reason=f"hit_count_below_threshold: {record.hit_count} < "
                f"{self.config.solidification_threshold}",
            )
        rate = record.success_count / record.hit_count if record.hit_count else 0.0
        if rate < self.config.success_rate_threshold:
            return SolidifyOutcome(
                status="skipped",
                reason=f"success_rate_below_threshold: {rate:.2f} < "
                f"{self.config.success_rate_threshold}",
            )
        return None

    # ------------------------------------------------------------ LLM

    def _evaluate(self, record: MemoryRecord) -> tuple[bool, list[str]]:
        payload = call_side_llm(
            self.side_llm,
            system=PROCEDURAL_EVAL_SYSTEM,
            user=_procedural_text(record),
            timeout_ms=self.config.side_llm_timeout_ms,
            purpose="程序性记忆评估",
        )
        if isinstance(payload, str):
            payload = parse_json_payload(payload, purpose="程序性记忆评估")
        if not isinstance(payload, Mapping):
            raise SchemaValidationError("评估返回值必须是对象", got=type(payload).__name__)
        ready = bool(payload.get("ready"))
        reasons = [str(item) for item in (payload.get("reasons") or ())]
        return ready, reasons

    def _generate_draft(self, record: MemoryRecord) -> SkillDraft:
        payload = call_side_llm(
            self.side_llm,
            system=SKILL_DRAFT_SYSTEM,
            user=_procedural_text(record),
            timeout_ms=self.config.side_llm_timeout_ms,
            purpose="SKILL.md 草稿生成",
        )
        if isinstance(payload, str):
            payload = parse_json_payload(payload, purpose="SKILL.md 草稿生成")
        return build_draft(payload, record, scope_level="global")

    # ------------------------------------------------------------ 落盘

    def _write_project_skill(
        self, draft: SkillDraft, record: MemoryRecord, project_root: str | Path
    ) -> SolidifyOutcome:
        project_draft = SkillDraft(
            name=draft.name,
            description=draft.description,
            steps=draft.steps,
            notes=draft.notes,
            tags=draft.tags,
            scope_level="project",
            source_memory_ids=_merge_sources(draft.source_memory_ids, record.id),
            version=draft.version,
            task_type=draft.task_type,
        )
        fields = SkillFields(
            name=project_draft.name,
            description=project_draft.description,
            version=project_draft.version,
            status="active",
            scope_level="project",
            source_memory_ids=project_draft.source_memory_ids,
            approved_by=None,
            approved_at=None,
            tags=project_draft.tags,
            created_at=utc_now_iso()[:10],
            updated_at=utc_now_iso()[:10],
        )
        text = render_skill(project_draft, fields)
        path = project_skill_dir(project_root, project_draft.name) / "SKILL.md"
        atomic_write(path, text)  # §6.7：项目级同名已存在时走覆盖（更新分支）
        self.store.mark_solidified(record.id)
        return SolidifyOutcome(
            status="active", skill_path=path, scope_level="project", reason="project_direct"
        )

    def _enter_approval(self, draft: SkillDraft, record: MemoryRecord) -> SolidifyOutcome:
        global_draft = SkillDraft(
            name=draft.name,
            description=draft.description,
            steps=draft.steps,
            notes=draft.notes,
            tags=draft.tags,
            scope_level="global",
            source_memory_ids=_merge_sources(draft.source_memory_ids, record.id),
            version=draft.version,
            task_type=draft.task_type,
        )
        trigger = (
            f"hit_count={record.hit_count}, "
            f"success_rate={record.success_count / record.hit_count:.2f}"
            if record.hit_count
            else "hit_count=0"
        )
        request, reused = self.approvals.create(global_draft, trigger_reason=trigger)
        reason = "reused_pending_draft" if reused else None
        if self.callback is not None:
            try:
                self.callback.request_approval(request)
            except Exception as exc:  # 回调失败不能让草稿丢失
                reason = f"callback_failed: {exc}"
        return SolidifyOutcome(
            status="pending",
            approval_id=request.approval_id,
            scope_level="global",
            reason=reason,
            reused_draft=reused,
        )


# ------------------------------------------------------------------ 草稿构造

def build_draft(payload: Any, record: MemoryRecord, scope_level: str = "global") -> SkillDraft:
    """把 LLM 输出规范化为草稿，并校验 §4.4 正文契约。"""
    if not isinstance(payload, Mapping):
        raise SchemaValidationError("草稿返回值必须是对象", got=type(payload).__name__)

    name = str(payload.get("name") or "").strip()
    if not _NAME_RE.match(name):
        raise SchemaValidationError(
            "Skill name 必须是 kebab-case（小写字母/数字/连字符）", value=name
        )
    steps = tuple(_clean_step(step) for step in (payload.get("steps") or ()))
    if not steps:
        raise SchemaValidationError("草稿缺少 steps")
    notes = tuple(str(note).strip() for note in (payload.get("notes") or ()) if str(note).strip())
    tags = tuple(str(tag).strip() for tag in (payload.get("tags") or ()) if str(tag).strip())

    draft = SkillDraft(
        name=name,
        description=str(payload.get("description") or "").strip() or name,
        steps=steps,
        notes=notes,
        tags=tags,
        scope_level=scope_level,
        source_memory_ids=(record.id,),
        task_type=record.task_type,
    )
    parse_body(draft.render_body())  # 渲染 → 解析回来，确认正文满足契约
    return draft


def _clean_step(step: Any) -> str:
    text = " ".join(str(step).split())
    if not text:
        raise SchemaValidationError("步骤不得为空")
    if text.startswith("#"):
        raise SchemaValidationError(f"步骤不得以标题开头：{text!r}")
    return text


def _procedural_text(record: MemoryRecord) -> str:
    lines = [f"记忆类型：{record.memory_type}", f"任务类型：{record.task_type or 'general'}"]
    lines.append(f"内容：{record.data}")
    if record.steps:
        lines.append("已知步骤：")
        for index, step in enumerate(record.steps, start=1):
            action = step.get("action") if isinstance(step, Mapping) else step
            command = step.get("command") if isinstance(step, Mapping) else None
            lines.append(f"{index}. {action}" + (f"（命令：{command}）" if command else ""))
    if record.tags:
        lines.append(f"标签：{', '.join(record.tags)}")
    return "\n".join(lines)


def _merge_sources(existing: tuple[str, ...], memory_id: str) -> tuple[str, ...]:
    if memory_id in existing:
        return existing
    return (*existing, memory_id)
