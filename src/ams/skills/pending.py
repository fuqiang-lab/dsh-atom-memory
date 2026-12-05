"""审批暂存区与状态机（说明书 §5.3、§6.1、§6.2、§10.3、组 E 裁决 E1）。

状态四态：``pending`` / ``approved`` / ``rejected`` / ``timeout``。
``timeout ≠ rejected``：只有 rejected 会累计到"同类连续被拒 3 次暂停固化"，
超时不触发该策略。

``.pending/{name}/`` 是记忆系统维护的**唯一内部状态目录**，只承载待决事项，
不是审计层（§1.2、§14 第 8 条）。权威数据是文件；数据库里的 ``approvals`` 表
只是索引，启动时可重建（ADR I3）。
"""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol, runtime_checkable

from ams import frontmatter
from ams.clock import to_iso, utc_now, utc_now_iso
from ams.config import Config
from ams.errors import ApprovalNotFoundError, SchemaValidationError
from ams.skills.model import SkillDraft, SkillFields, render_body
from ams.skills.paths import (
    atomic_write,
    global_skill_dir,
    pending_root,
    pending_skill_dir,
)
from ams.skills.render import parse_skill, render_skill
from ams.storage.db import Database

ApprovalStatus = Literal["pending", "approved", "rejected", "timeout"]
APPROVAL_STATUSES: tuple[str, ...] = ("pending", "approved", "rejected", "timeout")
DEFAULT_APPROVER = "user"


@runtime_checkable
class ApprovalCallback(Protocol):
    """§6.2：请求 Agent 运行时向用户呈现草稿并征询同意（传输方式由运行时决定）。"""

    def request_approval(self, request: "ApprovalRequest") -> None:
        ...


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """``request.json`` 的内容（§5.3 元数据结构）。"""

    approval_id: str
    skill_name: str
    scope_level: str
    draft_path: str
    created_at: str
    expires_at: str
    status: ApprovalStatus = "pending"
    source_memory_ids: tuple[str, ...] = ()
    trigger_reason: str = ""
    summary: str = ""
    rejection_reason: str | None = None
    steps_preview: tuple[str, ...] = ()

    @property
    def is_pending(self) -> bool:
        return self.status == "pending"

    def to_mapping(self) -> dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "skill_name": self.skill_name,
            "scope_level": self.scope_level,
            "draft_path": self.draft_path,
            "source_memory_ids": list(self.source_memory_ids),
            "trigger_reason": self.trigger_reason,
            "summary": self.summary,
            "created_at": self.created_at,
            "status": self.status,
            "expires_at": self.expires_at,
            "rejection_reason": self.rejection_reason,
            "steps_preview": list(self.steps_preview),
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, draft_path: str | None = None) -> "ApprovalRequest":
        try:
            approval_id = str(data["approval_id"])
            skill_name = str(data["skill_name"])
        except KeyError as exc:
            raise SchemaValidationError(f"request.json 缺字段 {exc}") from exc
        status = str(data.get("status", "pending"))
        if status not in APPROVAL_STATUSES:
            raise SchemaValidationError("request.json 的 status 非法", value=status)
        return cls(
            approval_id=approval_id,
            skill_name=skill_name,
            scope_level=str(data.get("scope_level", "global")),
            draft_path=draft_path or str(data.get("draft_path", "")),
            created_at=str(data.get("created_at") or utc_now_iso()),
            expires_at=str(data.get("expires_at") or utc_now_iso()),
            status=status,  # type: ignore[arg-type]
            source_memory_ids=tuple(str(item) for item in (data.get("source_memory_ids") or ())),
            trigger_reason=str(data.get("trigger_reason") or ""),
            summary=str(data.get("summary") or ""),
            rejection_reason=data.get("rejection_reason"),
            steps_preview=tuple(str(item) for item in (data.get("steps_preview") or ())),
        )


class ApprovalStore:
    """基于 ``.pending/`` 文件的审批状态机。"""

    def __init__(self, config: Config, db: Database | None = None) -> None:
        self.config = config
        # 文件是权威数据；DB 只用于回答"已决审批"的状态查询（§10.3 check_approval）。
        # 已决草稿会离开 .pending/，没有这张表就查不到 approved/rejected/timeout。
        self.db = db

    # ------------------------------------------------------------ 查询

    def list_pending(self) -> list[ApprovalRequest]:
        root = pending_root(self.config)
        if not root.is_dir():
            return []
        requests: list[ApprovalRequest] = []
        for directory in sorted(root.iterdir(), key=lambda item: item.name):
            request = self._read_request(directory)
            if request is not None and request.is_pending:
                requests.append(request)
        return requests

    def find_pending(self, skill_name: str) -> ApprovalRequest | None:
        return self._read_request(pending_skill_dir(self.config, skill_name))

    def get(self, approval_id: str) -> ApprovalRequest:
        for request in self._all_requests():
            if request.approval_id == approval_id:
                return request
        recorded = self._read_record(approval_id)
        if recorded is not None:
            return recorded
        raise ApprovalNotFoundError("未知的 approval_id", approval_id=approval_id)

    def check(self, approval_id: str) -> ApprovalRequest:
        """§10.3 ``check_approval``。"""
        return self.get(approval_id)

    # ------------------------------------------------------------ 创建（草稿复用）

    def create(
        self,
        draft: SkillDraft,
        *,
        trigger_reason: str,
        expires_days: int | None = None,
    ) -> tuple[ApprovalRequest, bool]:
        """写暂存区并发起审批；同名草稿在 pending 期间复用（§5.3 硬约束）。

        返回 ``(请求, 是否复用)``。复用时只刷新草稿正文，``approval_id`` 与
        ``created_at`` 保持不变，避免审批队列与用户视角的 ID 漂移。
        """
        existing = self.find_pending(draft.name)
        if existing is not None:
            self._write_draft_file(draft, existing.approval_id)
            return existing, True

        days = self.config.approval_timeout_days if expires_days is None else expires_days
        approval_id = f"apr_{uuid.uuid4().hex[:12]}"
        self._write_draft_file(draft, approval_id)
        request = ApprovalRequest(
            approval_id=approval_id,
            skill_name=draft.name,
            scope_level="global",
            draft_path=str(pending_skill_dir(self.config, draft.name) / "SKILL.md"),
            created_at=utc_now_iso(),
            expires_at=to_iso(utc_now().replace(microsecond=0)),
            source_memory_ids=draft.source_memory_ids,
            trigger_reason=trigger_reason,
            summary=draft.summary,
            steps_preview=draft.steps_preview,
        )
        request = replace(request, expires_at=_expires_at(days))
        self._write_request(request)
        return request, False

    # ------------------------------------------------------------ 决策

    def resolve(
        self,
        approval_id: str,
        decision: Literal["approved", "rejected"],
        reason: str | None = None,
        *,
        approved_by: str = DEFAULT_APPROVER,
    ) -> ApprovalRequest:
        """§10.3 ``resolve_approval``：approved 落正式目录，rejected 保留草稿。"""
        if decision not in ("approved", "rejected"):
            raise SchemaValidationError(
                "decision 必须是 approved/rejected", value=decision
            )
        request = self.get(approval_id)
        if not request.is_pending:
            raise SchemaValidationError(
                "只有 pending 状态的审批可以被决策", approval_id=approval_id, status=request.status
            )
        if decision == "rejected" and not (reason or "").strip():
            raise SchemaValidationError("拒绝审批必须给出 reason（§6.2）")

        if decision == "approved":
            self._activate(request, approved_by=approved_by)
            updated = replace(request, status="approved")
            # 已决记录只进 DB 索引：'.pending/' 只承载待决事项（§14 第 8 条），
            # 但 §10.3 check_approval 需要能回答 approved 状态。
            self._record(updated)
            self._remove_pending_dir(request.skill_name)
            return updated

        updated = replace(request, status="rejected", rejection_reason=reason)
        self._write_request(updated)
        return updated

    def expire(self, *, force: bool = False) -> list[ApprovalRequest]:
        """把过期未决草稿转 ``timeout``（§6.8 每小时任务；E1：不等于 rejected）。"""
        now = utc_now_iso()
        expired: list[ApprovalRequest] = []
        for request in self.list_pending():
            if force or request.expires_at <= now:
                updated = replace(request, status="timeout")
                self._write_request(updated)
                expired.append(updated)
        return expired

    # ------------------------------------------------------------ 内部

    def _all_requests(self) -> list[ApprovalRequest]:
        root = pending_root(self.config)
        if not root.is_dir():
            return []
        found: list[ApprovalRequest] = []
        for directory in sorted(root.iterdir(), key=lambda item: item.name):
            request = self._read_request(directory)
            if request is not None:
                found.append(request)
        return found

    def _read_request(self, directory: Path) -> ApprovalRequest | None:
        path = directory / "request.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        return ApprovalRequest.from_mapping(data, draft_path=str(directory / "SKILL.md"))

    def _write_request(self, request: ApprovalRequest) -> None:
        directory = pending_skill_dir(self.config, request.skill_name)
        atomic_write(
            directory / "request.json",
            json.dumps(request.to_mapping(), ensure_ascii=False, indent=2) + "\n",
        )
        self._record(request)

    def sync_from_files(self) -> int:
        """启动时把 ``.pending/`` 全量扫描进 DB 索引（§11 #12：重启不丢审批状态）。

        文件是权威数据，这里只是重建索引；已决记录留在表里，不会被清除。
        """
        if self.db is None:
            return 0
        count = 0
        for request in self._all_requests():
            self._record(request)
            count += 1
        return count

    # ------------------------------------------------------------ DB 索引（可选）

    def _record(self, request: ApprovalRequest) -> None:
        if self.db is None:
            return
        self.db.write(
            "INSERT INTO approvals (approval_id, skill_name, scope_level, draft_path, "
            "source_memory_ids, trigger_reason, summary, status, created_at, expires_at, "
            "rejection_reason, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(approval_id) DO UPDATE SET status = excluded.status, "
            "rejection_reason = excluded.rejection_reason, updated_at = excluded.updated_at, "
            "draft_path = excluded.draft_path",
            (
                request.approval_id,
                request.skill_name,
                request.scope_level,
                request.draft_path,
                json.dumps(list(request.source_memory_ids), ensure_ascii=False),
                request.trigger_reason,
                request.summary,
                request.status,
                request.created_at,
                request.expires_at,
                request.rejection_reason,
                utc_now_iso(),
            ),
        )

    def _read_record(self, approval_id: str) -> ApprovalRequest | None:
        if self.db is None:
            return None
        row = self.db.query_one("SELECT * FROM approvals WHERE approval_id = ?", (approval_id,))
        if row is None:
            return None
        return ApprovalRequest(
            approval_id=row["approval_id"],
            skill_name=row["skill_name"],
            scope_level=row["scope_level"],
            draft_path=row["draft_path"],
            created_at=row["created_at"],
            expires_at=row["expires_at"],
            status=row["status"],
            source_memory_ids=tuple(json.loads(row["source_memory_ids"] or "[]")),
            trigger_reason=row["trigger_reason"] or "",
            summary=row["summary"] or "",
            rejection_reason=row["rejection_reason"],
        )

    def _write_draft_file(self, draft: SkillDraft, approval_id: str) -> None:
        fields = SkillFields(
            name=draft.name,
            description=draft.description,
            version=draft.version,
            status="pending_approval",
            scope_level="global",
            source_memory_ids=draft.source_memory_ids,
            tags=draft.tags,
            created_at=utc_now_iso()[:10],
            updated_at=utc_now_iso()[:10],
        )
        text = render_skill(draft, fields)
        atomic_write(pending_skill_dir(self.config, draft.name) / "SKILL.md", text)

    def _activate(self, request: ApprovalRequest, *, approved_by: str) -> Path:
        """把草稿移入正式目录：status=active 且补齐 approved_by / approved_at。"""
        source = pending_skill_dir(self.config, request.skill_name) / "SKILL.md"
        document = parse_skill(source.read_text(encoding="utf-8"), path=source)
        fields = replace(
            document.fields,
            status="active",
            scope_level="global",
            approved_by=approved_by,
            approved_at=utc_now_iso(),
            updated_at=utc_now_iso()[:10],
        )
        target = global_skill_dir(self.config, request.skill_name) / "SKILL.md"
        body = render_body(document.body.steps, document.body.notes)
        atomic_write(target, frontmatter.render(fields.to_mapping(), body))
        # 门禁复核：任何路径都不该产出缺 approved_by 的全局 Skill（§11 #13）
        parse_skill(target.read_text(encoding="utf-8"), path=target)
        return target

    def _remove_pending_dir(self, skill_name: str) -> None:
        directory = pending_skill_dir(self.config, skill_name)
        if directory.is_dir():
            shutil.rmtree(directory, ignore_errors=True)


def _expires_at(days: int) -> str:
    from datetime import timedelta

    return to_iso(utc_now().replace(microsecond=0) + timedelta(days=days))
