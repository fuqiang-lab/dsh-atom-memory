"""memories 主集合的存取（说明书 §4.1、§5.1 步骤 2–4）。

- 去重键：完整 scope + 文本 MD5（§4.1 ``hash``）。用 ``ON CONFLICT DO NOTHING``
  让"查重 → 写入"的竞态退化为一次幂等插入，而不是先读后写。
- 记忆删除必须同步清理实体链接（§4.5.4、§11 #5）。
- ``source`` 与 ``attributed_to`` 正交：前者记"怎么进来的"（``manual`` 用户显式写入 /
  ``auto`` 系统抽取），取代检测只保护 ``manual``；后者记"谁说的"。默认 ``auto``，
  只有 Agent 运行时明确知道"这是用户显式要求记住的"时才传 ``manual``。
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from typing import Any, Sequence

from ams.clock import add_days_iso, parse_iso, utc_now_iso
from ams.config import Config
from ams.entities.store import EntityStore
from ams.errors import InvalidScopeError, SchemaValidationError
from ams.scope import Scope
from ams.storage import vec_index
from ams.storage.db import Database, row_field
from ams.storage.vectors import decode, encode

ATTRIBUTED_TO_VALUES: tuple[str, ...] = ("user", "agent", "system", "external")
MEMORY_TYPES: tuple[str, ...] = ("atomic_fact", "lesson", "procedural_memory")
MEMORY_SOURCES: tuple[str, ...] = ("manual", "auto")
FORGET_REASONS: tuple[str, ...] = ("user", "llm", "privacy", "expired")

_INSERT_FACT_SQL = """
INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized,
                      tenant_id, user_id, agent_id, project_id, attributed_to,
                      tags_json, source_memory_ids, source_episode_ids,
                      entity_link_status, source, vector, created_at)
VALUES (?, 'atomic_fact', ?, ?, ?, ?, ?, ?, ?, ?, '[]', '[]', '[]', 'pending', ?, ?, ?)
ON CONFLICT (tenant_id, user_id, agent_id, project_id, data_hash) DO NOTHING
"""


_INSERT_LESSON_SQL = """
INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized,
                      tenant_id, user_id, agent_id, project_id, attributed_to,
                      lesson_kind, task_type, severity, outcome, tags_json,
                      source_memory_ids, source_episode_ids,
                      entity_link_status, source, vector, created_at)
VALUES (?, 'lesson', ?, ?, ?, ?, ?, ?, '', ?, ?, ?, ?, ?, ?, ?, '[]', 'pending', ?, ?, ?)
ON CONFLICT (tenant_id, user_id, agent_id, project_id, data_hash) DO NOTHING
"""


_INSERT_PROCEDURAL_SQL = """
INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized,
                      tenant_id, user_id, agent_id, project_id, attributed_to,
                      task_type, outcome, steps_json, tags_json,
                      entity_link_status, source, vector, created_at)
VALUES (?, 'procedural_memory', ?, ?, ?, ?, ?, ?, ?, 'agent', ?, ?, ?, ?, 'skipped', ?, ?, ?)
ON CONFLICT (tenant_id, user_id, agent_id, project_id, data_hash) DO NOTHING
"""

_RECORD_OUTCOME_SQL = """
UPDATE memories
   SET hit_count     = hit_count + 1,
       success_count = success_count + ?,
       last_hit_at   = ?
 WHERE id = ? AND memory_type = 'procedural_memory'
"""


def memory_hash(text: str) -> str:
    """写入去重用的文本 MD5（§4.1）。归一化只做空白折叠，不改写内容。"""
    normalized = " ".join(text.split())
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def _require_choice(field: str, value: str, allowed: Sequence[str]) -> None:
    """枚举校验：写错枚举必须在写入前报错，不能靠数据库 CHECK 事后拦。"""
    if value not in allowed:
        raise SchemaValidationError(
            f"{field} 不在枚举内", value=value, allowed=list(allowed)
        )


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    id: str
    memory_type: str
    data: str
    data_hash: str
    text_lemmatized: str
    tenant_id: str
    user_id: str
    agent_id: str
    project_id: str
    attributed_to: str
    lesson_kind: str | None
    task_type: str | None
    severity: str | None
    outcome: str | None
    tags: tuple[str, ...]
    steps: tuple[dict[str, Any], ...]
    source_memory_ids: tuple[str, ...]
    source_episode_ids: tuple[str, ...]
    entity_link_status: str
    solidified: bool
    hit_count: int
    success_count: int
    last_hit_at: str | None
    created_at: str
    # ---- 遗忘与衰减（002 迁移新增；迁移前的行按默认值补齐）----
    source: str = "auto"
    expires_at: str | None = None
    superseded_by: str | None = None
    superseded_at: str | None = None
    forgotten_at: str | None = None
    forget_reason: str | None = None
    retention_until: str | None = None
    last_accessed_at: str | None = None
    access_count: int = 0

    @property
    def forgotten(self) -> bool:
        """已软删除：物理行仍在，但默认不返回、实体有效链接已迁走。"""
        return self.forgotten_at is not None

    @property
    def superseded(self) -> bool:
        return self.superseded_by is not None

    def is_expired(self, now: str | None = None) -> bool:
        """到点即默认不返回；时间统一为 UTC ISO8601 文本，可直接字符串比较（ADR I5）。"""
        if self.expires_at is None:
            return False
        return self.expires_at <= (now or utc_now_iso())

    @classmethod
    def from_row(cls, row: Any) -> "MemoryRecord":
        return cls(
            id=row["id"],
            memory_type=row["memory_type"],
            data=row["data"],
            data_hash=row["data_hash"],
            text_lemmatized=row["text_lemmatized"],
            tenant_id=row["tenant_id"],
            user_id=row["user_id"],
            agent_id=row["agent_id"],
            project_id=row["project_id"],
            attributed_to=row["attributed_to"],
            lesson_kind=row["lesson_kind"],
            task_type=row["task_type"],
            severity=row["severity"],
            outcome=row["outcome"],
            tags=tuple(json.loads(row["tags_json"] or "[]")),
            steps=tuple(json.loads(row["steps_json"] or "[]")),
            source_memory_ids=tuple(json.loads(row["source_memory_ids"] or "[]")),
            source_episode_ids=tuple(json.loads(row["source_episode_ids"] or "[]")),
            entity_link_status=row["entity_link_status"],
            solidified=bool(row["solidified"]),
            hit_count=int(row["hit_count"]),
            success_count=int(row["success_count"]),
            last_hit_at=row["last_hit_at"],
            created_at=row["created_at"],
            source=row_field(row, "source", "auto") or "auto",
            expires_at=row_field(row, "expires_at"),
            superseded_by=row_field(row, "superseded_by"),
            superseded_at=row_field(row, "superseded_at"),
            forgotten_at=row_field(row, "forgotten_at"),
            forget_reason=row_field(row, "forget_reason"),
            retention_until=row_field(row, "retention_until"),
            last_accessed_at=row_field(row, "last_accessed_at"),
            access_count=int(row_field(row, "access_count", 0) or 0),
        )


# 遗忘操作的状态码：结果是数据不是异常，调用方据此分支（与 LifecycleOutcome 同风格）
FORGET_STATUS_FORGOTTEN = "forgotten"
FORGET_STATUS_ALREADY_FORGOTTEN = "already_forgotten"
FORGET_STATUS_NOT_FOUND = "not_found"
RESTORE_STATUS_RESTORED = "restored"
RESTORE_STATUS_NOT_FORGOTTEN = "not_forgotten"
RESTORE_STATUS_NOT_FOUND = "not_found"
PURGE_STATUS_DELETED = "deleted"
PURGE_STATUS_NOT_FOUND = "not_found"
EXPIRY_STATUS_SET = "expiry_set"
EXPIRY_STATUS_CLEARED = "expiry_cleared"
SUPERSEDE_STATUS_SUPERSEDED = "superseded"
SUPERSEDE_STATUS_ALREADY = "already_superseded"
SUPERSEDE_STATUS_MANUAL_PROTECTED = "manual_protected"
SUPERSEDE_STATUS_SUCCESSOR_NOT_FOUND = "successor_not_found"
BATCH_STATUS_PREVIEW = "preview"
BATCH_STATUS_APPLIED = "applied"

PREVIEW_SAMPLE_LIMIT = 20
_EXECUTED_STATUSES = frozenset({FORGET_STATUS_FORGOTTEN, PURGE_STATUS_DELETED})


@dataclass(frozen=True, slots=True)
class ForgetOutcome:
    """一次遗忘类操作的结果：状态 + 链接迁移计数（日志与断言都用它）。"""

    memory_id: str
    status: str
    forget_reason: str | None = None
    retention_until: str | None = None
    links_moved: int = 0
    links_restored: int = 0
    links_purged: int = 0

    @property
    def ok(self) -> bool:
        return self.status in _EXECUTED_STATUSES


@dataclass(frozen=True, slots=True)
class BatchForgetOutcome:
    """批量遗忘的结果；``status == "preview"`` 时**什么都没做**，需二次调用确认。"""

    status: str
    affected: int = 0
    sample_ids: tuple[str, ...] = ()
    hard: bool = False
    results: tuple[ForgetOutcome, ...] = ()

    @property
    def executed(self) -> bool:
        return self.status == BATCH_STATUS_APPLIED


class MemoryStore:
    def __init__(self, db: Database, config: Config) -> None:
        self.db = db
        self.config = config

    # ------------------------------------------------------------ 查询

    def get(self, memory_id: str) -> MemoryRecord | None:
        row = self.db.query_one("SELECT * FROM memories WHERE id = ?", (memory_id,))
        return None if row is None else MemoryRecord.from_row(row)

    def exists(self, memory_id: str) -> bool:
        return self.db.scalar("SELECT 1 FROM memories WHERE id = ?", (memory_id,)) is not None

    def find_by_hash(self, scope: Scope, data_hash: str) -> MemoryRecord | None:
        clause, params = scope.memory_filter()
        row = self.db.query_one(
            f"SELECT * FROM memories WHERE {clause} AND data_hash = ?", (*params, data_hash)
        )
        return None if row is None else MemoryRecord.from_row(row)

    def existing_hashes(self, scope: Scope, hashes: Sequence[str]) -> set[str]:
        if not hashes:
            return set()
        clause, params = scope.memory_filter()
        placeholders = ", ".join("?" for _ in hashes)
        rows = self.db.query(
            f"SELECT data_hash FROM memories WHERE {clause} AND data_hash IN ({placeholders})",
            (*params, *hashes),
        )
        return {row["data_hash"] for row in rows}

    def vector_of(self, memory_id: str) -> list[float] | None:
        row = self.db.query_one("SELECT vector FROM memories WHERE id = ?", (memory_id,))
        if row is None or row["vector"] is None:
            return None
        return decode(row["vector"])

    # ------------------------------------------------------------ 写入

    def insert_fact(
        self,
        *,
        scope: Scope,
        text: str,
        text_lemmatized: str,
        data_hash: str,
        vector: Sequence[float],
        attributed_to: str,
        source: str = "auto",
        memory_id: str | None = None,
    ) -> str | None:
        """插入一条原子事实；命中 scope+hash 去重时返回 None。"""
        _require_choice("attributed_to", attributed_to, ATTRIBUTED_TO_VALUES)
        _require_choice("source", source, MEMORY_SOURCES)
        if len(vector) != self.config.embedding_dim:
            raise SchemaValidationError(
                "记忆向量维度不符",
                expected=self.config.embedding_dim,
                actual=len(vector),
            )
        columns = scope.columns()
        new_id = memory_id or f"mem_{uuid.uuid4().hex[:12]}"
        changed = self.db.write(
            _INSERT_FACT_SQL,
            (
                new_id,
                text,
                data_hash,
                text_lemmatized,
                columns["tenant_id"],
                columns["user_id"],
                columns["agent_id"],
                columns["project_id"],
                attributed_to,
                source,
                encode(vector),
                utc_now_iso(),
            ),
        )
        if not changed:
            return None
        vec_index.upsert_memory(self.db, new_id, columns["tenant_id"], vector)
        return new_id

    def insert_lesson(
        self,
        *,
        scope: Scope,
        text: str,
        text_lemmatized: str,
        data_hash: str,
        vector: Sequence[float],
        lesson_kind: str,
        task_type: str,
        severity: str,
        outcome: str,
        tags: Sequence[str] = (),
        source_memory_ids: Sequence[str] = (),
        attributed_to: str = "agent",
        source: str = "auto",
        memory_id: str | None = None,
    ) -> str | None:
        """插入一条**全局**经验教训（§5.2：项目级教训落文件，不进 memories）。"""
        if not scope.is_global:
            raise SchemaValidationError(
                "全局教训的 scope 不能带 project_id", project_id=scope.project_id
            )
        _require_choice("attributed_to", attributed_to, ATTRIBUTED_TO_VALUES)
        _require_choice("source", source, MEMORY_SOURCES)
        if len(vector) != self.config.embedding_dim:
            raise SchemaValidationError(
                "记忆向量维度不符", expected=self.config.embedding_dim, actual=len(vector)
            )
        columns = scope.columns()
        new_id = memory_id or f"les_{uuid.uuid4().hex[:12]}"
        changed = self.db.write(
            _INSERT_LESSON_SQL,
            (
                new_id,
                text,
                data_hash,
                text_lemmatized,
                columns["tenant_id"],
                columns["user_id"],
                columns["agent_id"],
                attributed_to,
                lesson_kind,
                task_type,
                severity,
                outcome,
                json.dumps(list(tags), ensure_ascii=False),
                json.dumps(list(source_memory_ids), ensure_ascii=False),
                source,
                encode(vector),
                utc_now_iso(),
            ),
        )
        if not changed:
            return None
        vec_index.upsert_memory(self.db, new_id, columns["tenant_id"], vector)
        return new_id

    def mark_solidified(self, memory_id: str, *, solidified: bool = True) -> None:
        """标记程序性记忆是否已固化为 Skill（§4.1 ``solidified``）。"""
        self.db.write(
            "UPDATE memories SET solidified = ? WHERE id = ?", (1 if solidified else 0, memory_id)
        )

    def insert_procedural(
        self,
        *,
        scope: Scope,
        data: str,
        text_lemmatized: str,
        data_hash: str,
        vector: Sequence[float],
        task_type: str,
        steps: Sequence[dict[str, Any]],
        tags: Sequence[str] = (),
        outcome: str = "success",
        source: str = "auto",
        memory_id: str | None = None,
    ) -> str | None:
        """插入程序性记忆（§5.1.5）。

        ``entity_link_status`` 直接置 ``skipped``：程序性记忆不进入检索候选池
        （§7.1 只取 atomic_fact / lesson），做实体链接是白花钱（ADR I19）。
        """
        _require_choice("source", source, MEMORY_SOURCES)
        if len(vector) != self.config.embedding_dim:
            raise SchemaValidationError(
                "记忆向量维度不符", expected=self.config.embedding_dim, actual=len(vector)
            )
        columns = scope.columns()
        new_id = memory_id or f"proc_{uuid.uuid4().hex[:12]}"
        changed = self.db.write(
            _INSERT_PROCEDURAL_SQL,
            (
                new_id,
                data,
                data_hash,
                text_lemmatized,
                columns["tenant_id"],
                columns["user_id"],
                columns["agent_id"],
                columns["project_id"],
                task_type,
                outcome,
                json.dumps(list(steps), ensure_ascii=False),
                json.dumps(list(tags), ensure_ascii=False),
                source,
                encode(vector),
                utc_now_iso(),
            ),
        )
        if not changed:
            return None
        vec_index.upsert_memory(self.db, new_id, columns["tenant_id"], vector)
        return new_id

    def record_procedural_outcome(self, memory_id: str, success: bool) -> bool:
        """单条 UPDATE 完成命中/成功计数自增（组 C 裁决 C2）。"""
        changed = self.db.write(
            _RECORD_OUTCOME_SQL, (1 if success else 0, utc_now_iso(), memory_id)
        )
        return bool(changed)

    def record_access(self, memory_ids: Sequence[str], *, now: str | None = None) -> int:
        """递增衰减用的访问记录：``access_count + 1`` 与 ``last_accessed_at`` 同一条 UPDATE。

        只对**真正进入注入预算**的记忆调用。给候选集记访问会让高频查询自我强化：
        每次都被召回但从未被注入的记忆会靠刷次数爬到最前面。已软删除的记忆不再记访问
        （它不会再被注入）。返回受影响行数。
        """
        ids = list(dict.fromkeys(memory_ids))
        if not ids:
            return 0
        placeholders = ", ".join("?" for _ in ids)
        return self.db.write(
            "UPDATE memories SET access_count = access_count + 1, last_accessed_at = ? "
            f"WHERE id IN ({placeholders}) AND forgotten_at IS NULL",
            (now or utc_now_iso(), *ids),
        )

    def set_entity_link_status(self, memory_id: str, status: str) -> None:
        self.db.write("UPDATE memories SET entity_link_status = ? WHERE id = ?", (status, memory_id))

    def attach_vector(self, memory_id: str, vector: Sequence[float]) -> None:
        record = self.get(memory_id)
        if record is None:
            raise SchemaValidationError("记忆不存在", memory_id=memory_id)
        self.db.write("UPDATE memories SET vector = ? WHERE id = ?", (encode(vector), memory_id))
        vec_index.upsert_memory(self.db, memory_id, record.tenant_id, vector)

    # ------------------------------------------------------------ 遗忘四形态

    def soft_delete(
        self,
        memory_id: str,
        scope: Scope,
        *,
        reason: str = "user",
        retention_days: int | None = None,
        now: str | None = None,
    ) -> ForgetOutcome:
        """软删除：默认不返回、保留期内可恢复、**必须迁移实体链接**。

        与过期/取代的本质区别就在这里：后两者只在检索层过滤，链接不动；软删除要把
        记忆从每个实体的有效链接移出、放进已遗忘列表，并递减 ``mention_count``。
        记忆标记与全部链接迁移在同一次事务内完成。

        ``reason='privacy'`` 时跳过保留期（``retention_until`` = 遗忘时刻），
        下次清理直接物理删除。
        """
        record = self.get(memory_id)
        if record is None:
            return ForgetOutcome(memory_id=memory_id, status=FORGET_STATUS_NOT_FOUND)
        _require_owner(record, scope)
        _require_choice("reason", reason, FORGET_REASONS)
        if record.forgotten:
            return ForgetOutcome(
                memory_id=memory_id,
                status=FORGET_STATUS_ALREADY_FORGOTTEN,
                forget_reason=record.forget_reason,
                retention_until=record.retention_until,
            )

        moment = now or utc_now_iso()
        days = self.config.soft_delete_retention_days if retention_days is None else retention_days
        retention_until = moment if reason == "privacy" else add_days_iso(moment, days)
        memory_scope = _scope_of(record)
        entities = EntityStore(self.db, self.config)
        moved = 0
        with self.db.transaction() as conn:
            changed = conn.execute(
                "UPDATE memories SET forgotten_at = ?, forget_reason = ?, retention_until = ? "
                "WHERE id = ? AND forgotten_at IS NULL",
                (moment, reason, retention_until, memory_id),
            ).rowcount
            if not changed:
                # 并发：另一个调用者抢先软删了它，链接已由它迁完，这里不重复迁移/递减
                return ForgetOutcome(
                    memory_id=memory_id, status=FORGET_STATUS_ALREADY_FORGOTTEN
                )
            for entity in entities.entities_linking(memory_scope, memory_id):
                if entities.forget_link(entity.id, memory_id, conn=conn) == "moved":
                    moved += 1

        return ForgetOutcome(
            memory_id=memory_id,
            status=FORGET_STATUS_FORGOTTEN,
            forget_reason=reason,
            retention_until=retention_until,
            links_moved=moved,
        )

    def restore(
        self,
        memory_id: str,
        scope: Scope,
        *,
        now: str | None = None,
    ) -> ForgetOutcome:
        """恢复软删除：把链接从"已遗忘"移回"有效"，并恢复 ``mention_count``。

        超过保留期被物理清除的记忆查不到行，返回 ``not_found``（不可恢复）。
        """
        record = self.get(memory_id)
        if record is None:
            return ForgetOutcome(memory_id=memory_id, status=RESTORE_STATUS_NOT_FOUND)
        _require_owner(record, scope)
        if not record.forgotten:
            return ForgetOutcome(memory_id=memory_id, status=RESTORE_STATUS_NOT_FORGOTTEN)

        memory_scope = _scope_of(record)
        entities = EntityStore(self.db, self.config)
        restored = 0
        with self.db.transaction() as conn:
            changed = conn.execute(
                "UPDATE memories SET forgotten_at = NULL, forget_reason = NULL, "
                "retention_until = NULL WHERE id = ? AND forgotten_at IS NOT NULL",
                (memory_id,),
            ).rowcount
            if not changed:
                return ForgetOutcome(memory_id=memory_id, status=RESTORE_STATUS_NOT_FORGOTTEN)
            for entity in entities.entities_referencing(memory_scope, memory_id):
                if entities.restore_link(entity.id, memory_id, conn=conn) == "restored":
                    restored += 1

        return ForgetOutcome(
            memory_id=memory_id, status=RESTORE_STATUS_RESTORED, links_restored=restored
        )

    def hard_delete(self, memory_id: str, scope: Scope, *, confirm: bool = False) -> ForgetOutcome:
        """物理删除（不可恢复）：两个链接列表都清干净，不留悬空引用。

        ``confirm`` 必须在后端校验——UI 确认拦不住脚本，这是最后一道防线。
        """
        if confirm is not True:
            raise SchemaValidationError(
                "物理删除必须显式确认",
                memory_id=memory_id,
                hint="hard_delete(memory_id, scope, confirm=True)",
            )
        record = self.get(memory_id)
        if record is None:
            return ForgetOutcome(memory_id=memory_id, status=PURGE_STATUS_NOT_FOUND)
        _require_owner(record, scope)

        memory_scope = _scope_of(record)
        entities = EntityStore(self.db, self.config)
        purged = 0
        with self.db.transaction() as conn:
            for entity in entities.entities_referencing(memory_scope, memory_id):
                if entities.purge_link(entity.id, memory_id, conn=conn):
                    purged += 1
            conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        # 向量索引是派生结构（ADR I2），删在事务外，与既有 delete() 口径一致
        vec_index.delete_memory(self.db, memory_id)
        return ForgetOutcome(
            memory_id=memory_id, status=PURGE_STATUS_DELETED, links_purged=purged
        )

    def set_expiry(self, memory_id: str, scope: Scope, expires_at: str | None) -> ForgetOutcome:
        """设置/清除过期时间。**不触碰实体链接**——过期只是检索层的过滤条件。"""
        record = self.get(memory_id)
        if record is None:
            return ForgetOutcome(memory_id=memory_id, status=FORGET_STATUS_NOT_FOUND)
        _require_owner(record, scope)
        if expires_at is not None:
            try:
                parse_iso(expires_at)
            except ValueError as exc:
                raise SchemaValidationError(
                    "expires_at 必须是 UTC ISO8601 文本", value=expires_at
                ) from exc
        self.db.write("UPDATE memories SET expires_at = ? WHERE id = ?", (expires_at, memory_id))
        return ForgetOutcome(
            memory_id=memory_id,
            status=EXPIRY_STATUS_SET if expires_at else EXPIRY_STATUS_CLEARED,
        )

    def supersede(
        self,
        memory_id: str,
        scope: Scope,
        *,
        by_memory_id: str,
        allow_manual: bool = False,
        now: str | None = None,
    ) -> ForgetOutcome:
        """取代：旧记忆默认不返回。**不触碰实体链接**（与软删除的本质区别）。

        ``source='manual'`` 的记忆只有 ``allow_manual=True``（用户显式操作）才可被取代，
        系统自动检测一律拒绝——用户明确表达不能被系统悄悄覆盖。
        """
        if memory_id == by_memory_id:
            raise SchemaValidationError("记忆不能取代自己", memory_id=memory_id)
        old = self.get(memory_id)
        if old is None:
            return ForgetOutcome(memory_id=memory_id, status=FORGET_STATUS_NOT_FOUND)
        _require_owner(old, scope)
        successor = self.get(by_memory_id)
        if successor is None:
            return ForgetOutcome(
                memory_id=memory_id, status=SUPERSEDE_STATUS_SUCCESSOR_NOT_FOUND
            )
        _require_owner(successor, scope)
        if old.source == "manual" and not allow_manual:
            return ForgetOutcome(
                memory_id=memory_id, status=SUPERSEDE_STATUS_MANUAL_PROTECTED
            )
        if old.superseded_by == by_memory_id:
            return ForgetOutcome(memory_id=memory_id, status=SUPERSEDE_STATUS_ALREADY)
        if self._supersede_chain_hits(by_memory_id, memory_id):
            raise SchemaValidationError(
                "取代会形成环", memory_id=memory_id, by_memory_id=by_memory_id
            )
        changed = self.db.write(
            "UPDATE memories SET superseded_by = ?, superseded_at = ? "
            "WHERE id = ? AND superseded_by IS NULL",
            (by_memory_id, now or utc_now_iso(), memory_id),
        )
        if not changed:  # 并发：已被另一条记忆取代
            return ForgetOutcome(memory_id=memory_id, status=SUPERSEDE_STATUS_ALREADY)
        return ForgetOutcome(memory_id=memory_id, status=SUPERSEDE_STATUS_SUPERSEDED)

    def _supersede_chain_hits(self, start: str, target: str, limit: int = 64) -> bool:
        """沿 ``superseded_by`` 向上找 ``target``，用于阻止取代成环。"""
        current: str | None = start
        for _ in range(limit):
            if current is None:
                return False
            if current == target:
                return True
            row = self.db.query_one("SELECT superseded_by FROM memories WHERE id = ?", (current,))
            current = None if row is None else row["superseded_by"]
        return True  # 链过长：视为异常，拒绝写入而不是让环悄悄形成

    def batch_forget(
        self,
        scope: Scope,
        *,
        reason: str = "user",
        memory_ids: Sequence[str] | None = None,
        memory_type: str | None = None,
        older_than: str | None = None,
        hard: bool = False,
        retention_days: int | None = None,
        confirm: bool = False,
    ) -> BatchForgetOutcome:
        """按作用域批量遗忘；影响行数超阈值或硬删除时，首次调用只返回**预览**。

        scope 过滤直接进 SQL（``scope.memory_filter``），因此跨作用域调用只会命中
        0 行，而不是删到别人的数据。
        """
        _require_choice("reason", reason, FORGET_REASONS)
        candidates = self._batch_candidates(
            scope, memory_ids=memory_ids, memory_type=memory_type, older_than=older_than, hard=hard
        )
        threshold = self.config.forget_batch_preview_threshold
        if not confirm and (hard or len(candidates) > threshold):
            return BatchForgetOutcome(
                status=BATCH_STATUS_PREVIEW,
                affected=len(candidates),
                sample_ids=tuple(candidates[:PREVIEW_SAMPLE_LIMIT]),
                hard=hard,
            )

        results: list[ForgetOutcome] = []
        for memory_id in candidates:
            if hard:
                results.append(self.hard_delete(memory_id, scope, confirm=True))
            else:
                results.append(
                    self.soft_delete(
                        memory_id,
                        scope,
                        reason=reason,
                        retention_days=retention_days,
                    )
                )
        executed = sum(1 for result in results if result.status in _EXECUTED_STATUSES)
        return BatchForgetOutcome(
            status=BATCH_STATUS_APPLIED,
            affected=executed,
            sample_ids=tuple(candidates[:PREVIEW_SAMPLE_LIMIT]),
            hard=hard,
            results=tuple(results),
        )

    def _batch_candidates(
        self,
        scope: Scope,
        *,
        memory_ids: Sequence[str] | None,
        memory_type: str | None,
        older_than: str | None,
        hard: bool,
    ) -> list[str]:
        clause, params = scope.memory_filter()
        where = [clause]
        values: list[Any] = list(params)
        if memory_ids is not None:
            if not memory_ids:
                return []
            where.append(f"id IN ({', '.join('?' for _ in memory_ids)})")
            values.extend(memory_ids)
        if memory_type is not None:
            where.append("memory_type = ?")
            values.append(memory_type)
        if older_than is not None:
            where.append("created_at <= ?")
            values.append(older_than)
        if not hard:
            where.append("forgotten_at IS NULL")
        rows = self.db.query(
            f"SELECT id FROM memories WHERE {' AND '.join(where)} ORDER BY created_at, id",
            tuple(values),
        )
        return [row["id"] for row in rows]

    # ------------------------------------------------------------ 清理


def _scope_of(record: MemoryRecord) -> Scope:
    """由记忆记录复原其作用域（维护任务与内部调用用它做归属校验）。"""
    return Scope.from_columns(
        record.tenant_id, record.user_id, record.agent_id, record.project_id
    )


def _require_owner(record: MemoryRecord, scope: Scope) -> None:
    """作用域归属校验：4 个分量必须完全一致，否则按跨作用域操作拒绝。"""
    columns = scope.columns()
    actual = {
        "tenant_id": record.tenant_id,
        "user_id": record.user_id,
        "agent_id": record.agent_id,
        "project_id": record.project_id,
    }
    if actual != columns:
        raise InvalidScopeError(
            "记忆不属于给定作用域", memory_id=record.id, memory_scope=actual, scope=scope.as_dict()
        )
