"""memories 主集合的存取（说明书 §4.1、§5.1 步骤 2–4）。

- 去重键：完整 scope + 文本 MD5（§4.1 ``hash``）。用 ``ON CONFLICT DO NOTHING``
  让"查重 → 写入"的竞态退化为一次幂等插入，而不是先读后写。
- 记忆删除必须同步清理实体链接（§4.5.4、§11 #5）。
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from typing import Any, Sequence

from ams.clock import utc_now_iso
from ams.config import Config
from ams.entities.store import EntityStore
from ams.errors import SchemaValidationError
from ams.scope import Scope
from ams.storage import vec_index
from ams.storage.db import Database
from ams.storage.vectors import decode, encode

ATTRIBUTED_TO_VALUES: tuple[str, ...] = ("user", "agent", "system", "external")
MEMORY_TYPES: tuple[str, ...] = ("atomic_fact", "lesson", "procedural_memory")

_INSERT_FACT_SQL = """
INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized,
                      tenant_id, user_id, agent_id, project_id, attributed_to,
                      tags_json, source_memory_ids, source_episode_ids,
                      entity_link_status, vector, created_at)
VALUES (?, 'atomic_fact', ?, ?, ?, ?, ?, ?, ?, ?, '[]', '[]', '[]', 'pending', ?, ?)
ON CONFLICT (tenant_id, user_id, agent_id, project_id, data_hash) DO NOTHING
"""


_INSERT_LESSON_SQL = """
INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized,
                      tenant_id, user_id, agent_id, project_id, attributed_to,
                      lesson_kind, task_type, severity, outcome, tags_json,
                      source_memory_ids, source_episode_ids,
                      entity_link_status, vector, created_at)
VALUES (?, 'lesson', ?, ?, ?, ?, ?, ?, '', ?, ?, ?, ?, ?, ?, ?, '[]', 'pending', ?, ?)
ON CONFLICT (tenant_id, user_id, agent_id, project_id, data_hash) DO NOTHING
"""


_INSERT_PROCEDURAL_SQL = """
INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized,
                      tenant_id, user_id, agent_id, project_id, attributed_to,
                      task_type, outcome, steps_json, tags_json,
                      entity_link_status, vector, created_at)
VALUES (?, 'procedural_memory', ?, ?, ?, ?, ?, ?, ?, 'agent', ?, ?, ?, ?, 'skipped', ?, ?)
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
        )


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
        memory_id: str | None = None,
    ) -> str | None:
        """插入一条原子事实；命中 scope+hash 去重时返回 None。"""
        if attributed_to not in ATTRIBUTED_TO_VALUES:
            raise SchemaValidationError(
                "attributed_to 不在枚举内", value=attributed_to, allowed=list(ATTRIBUTED_TO_VALUES)
            )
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
        memory_id: str | None = None,
    ) -> str | None:
        """插入一条**全局**经验教训（§5.2：项目级教训落文件，不进 memories）。"""
        if not scope.is_global:
            raise SchemaValidationError(
                "全局教训的 scope 不能带 project_id", project_id=scope.project_id
            )
        if attributed_to not in ATTRIBUTED_TO_VALUES:
            raise SchemaValidationError(
                "attributed_to 不在枚举内", value=attributed_to, allowed=list(ATTRIBUTED_TO_VALUES)
            )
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
        memory_id: str | None = None,
    ) -> str | None:
        """插入程序性记忆（§5.1.5）。

        ``entity_link_status`` 直接置 ``skipped``：程序性记忆不进入检索候选池
        （§7.1 只取 atomic_fact / lesson），做实体链接是白花钱（ADR I19）。
        """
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

    def set_entity_link_status(self, memory_id: str, status: str) -> None:
        self.db.write("UPDATE memories SET entity_link_status = ? WHERE id = ?", (status, memory_id))

    def attach_vector(self, memory_id: str, vector: Sequence[float]) -> None:
        record = self.get(memory_id)
        if record is None:
            raise SchemaValidationError("记忆不存在", memory_id=memory_id)
        self.db.write("UPDATE memories SET vector = ? WHERE id = ?", (encode(vector), memory_id))
        vec_index.upsert_memory(self.db, memory_id, record.tenant_id, vector)

    # ------------------------------------------------------------ 删除与清理

    def delete(self, memory_id: str) -> bool:
        """删除记忆并同步移除所有实体链接（§4.5.4：悬空引用防护）。"""
        record = self.get(memory_id)
        if record is None:
            return False
        scope = Scope(
            tenant_id=record.tenant_id,
            user_id=record.user_id or None,
            agent_id=record.agent_id or None,
            project_id=record.project_id or None,
        )
        # 重算实体的 mention_count 时必须走 remove_link（先读后写在这里是安全的，
        # 因为删除是低频路径，且 remove_link 内部以整数组替换保证一致性）。
        store = EntityStore(self.db, self.config)
        for entity in store.entities_linking(scope, memory_id):
            store.remove_link(entity.id, memory_id)
        self.db.write("DELETE FROM memories WHERE id = ?", (memory_id,))
        vec_index.delete_memory(self.db, memory_id)
        return True
