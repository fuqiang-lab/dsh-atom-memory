"""实体集合的存取（说明书 §4.2、§4.5.3、§4.5.4、§4.5.6）。

两个硬约束在此落地：

- **scope 过滤必须在 SQL 里**（§4.5.6）：``candidates`` 的 WHERE 只含 tenant/user 门控，
  不做"先全量取回再在应用层筛掉"的实现。
- **链接更新必须原子**（§4.5.4、§11 #1）：追加与 ``mention_count`` 自增同一条 UPDATE，
  并顺带做三件事——去重（重复链接不重复计数）、容量上限判断（超限只打
  ``truncated_pending`` 标记，淘汰交给维护任务，ADR-0001 B4）、更新时间戳。

遗忘功能依赖同一套原子性：软删除把链接**迁到** ``forgotten_memory_ids``
（``forget_link`` / ``restore_link``），硬删除把链接从两个列表**都移除**
（``purge_link``）。三者都是单条 UPDATE，因此与并发的 ``append_link`` 不会互相覆盖。
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

from ams.clock import utc_now_iso
from ams.config import Config
from ams.entities.extract import ENTITY_TYPES
from ams.errors import SchemaValidationError
from ams.scope import Scope
from ams.storage import vec_index
from ams.storage.db import Database, row_field
from ams.storage.vectors import cosine, decode, encode

AppendOutcome = Literal["appended", "duplicate", "capacity", "missing"]
LinkMoveOutcome = Literal["moved", "already_forgotten", "absent"]
RestoreLinkOutcome = Literal["restored", "already_active", "absent"]

_APPEND_SQL = """
UPDATE entities
   SET linked_memory_ids = json_insert(linked_memory_ids, '$[#]', ?1),
       mention_count     = mention_count + 1,
       updated_at        = ?2
 WHERE id = ?3
   AND NOT EXISTS (SELECT 1 FROM json_each(entities.linked_memory_ids) WHERE json_each.value = ?1)
   AND json_array_length(linked_memory_ids) < ?4
"""

# 软删除的链接迁移：有效列表移除 + 已遗忘列表追加 + 计数递减，**同一条 UPDATE**。
# 三重守卫让它幂等：不在有效列表里（已迁过 / 本就没链）不动、已在已遗忘列表里不动。
_FORGET_LINK_SQL = """
UPDATE entities
   SET linked_memory_ids    = COALESCE(
         (SELECT json_group_array(value) FROM json_each(entities.linked_memory_ids)
           WHERE value != ?1), '[]'),
       forgotten_memory_ids = json_insert(forgotten_memory_ids, '$[#]', ?1),
       mention_count        = mention_count - 1,
       updated_at           = ?2
 WHERE id = ?3
   AND mention_count > 0
   AND EXISTS (SELECT 1 FROM json_each(entities.linked_memory_ids) WHERE value = ?1)
   AND NOT EXISTS (SELECT 1 FROM json_each(entities.forgotten_memory_ids) WHERE value = ?1)
"""

# 恢复：反向迁移，计数加回。容量只在恢复时才可能重新超限，超限就回到 B4 的
# "打 truncated_pending 标记、淘汰交给维护任务"路径，而不是拒绝恢复。
_RESTORE_LINK_SQL = """
UPDATE entities
   SET linked_memory_ids    = json_insert(linked_memory_ids, '$[#]', ?1),
       forgotten_memory_ids = COALESCE(
         (SELECT json_group_array(value) FROM json_each(entities.forgotten_memory_ids)
           WHERE value != ?1), '[]'),
       mention_count        = mention_count + 1,
       truncated_pending    = CASE WHEN json_array_length(linked_memory_ids) + 1 > ?4
                                   THEN 1 ELSE truncated_pending END,
       updated_at           = ?2
 WHERE id = ?3
   AND EXISTS (SELECT 1 FROM json_each(entities.forgotten_memory_ids) WHERE value = ?1)
   AND NOT EXISTS (SELECT 1 FROM json_each(entities.linked_memory_ids) WHERE value = ?1)
"""

# 硬删除：两个列表都要清干净，不留悬空引用。只在有效列表里出现时才递减计数，
# 已遗忘的链接早已减过一次，不能减两遍。
_PURGE_LINK_SQL = """
UPDATE entities
   SET linked_memory_ids    = COALESCE(
         (SELECT json_group_array(value) FROM json_each(entities.linked_memory_ids)
           WHERE value != ?1), '[]'),
       forgotten_memory_ids = COALESCE(
         (SELECT json_group_array(value) FROM json_each(entities.forgotten_memory_ids)
           WHERE value != ?1), '[]'),
       mention_count        = mention_count - (CASE
         WHEN mention_count > 0
          AND EXISTS (SELECT 1 FROM json_each(entities.linked_memory_ids) WHERE value = ?1)
         THEN 1 ELSE 0 END),
       updated_at           = ?2
 WHERE id = ?3
   AND (EXISTS (SELECT 1 FROM json_each(entities.linked_memory_ids) WHERE value = ?1)
        OR EXISTS (SELECT 1 FROM json_each(entities.forgotten_memory_ids) WHERE value = ?1))
"""


@dataclass(frozen=True, slots=True)
class EntityRecord:
    id: str
    canonical_name: str
    entity_type: str
    tenant_id: str
    user_scope: str
    linked_memory_ids: tuple[str, ...]
    mention_count: int
    truncated: bool
    truncated_pending: bool
    created_at: str
    updated_at: str
    # 软删除迁出的记忆 ID（002 迁移新增）；恢复时从这里迁回 linked_memory_ids。
    forgotten_memory_ids: tuple[str, ...] = ()

    @classmethod
    def from_row(cls, row: Any) -> "EntityRecord":
        return cls(
            id=row["id"],
            canonical_name=row["canonical_name"],
            entity_type=row["entity_type"],
            tenant_id=row["tenant_id"],
            user_scope=row["user_scope"],
            linked_memory_ids=tuple(json.loads(row["linked_memory_ids"] or "[]")),
            mention_count=int(row["mention_count"]),
            truncated=bool(row["truncated"]),
            truncated_pending=bool(row["truncated_pending"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            forgotten_memory_ids=tuple(
                json.loads(row_field(row, "forgotten_memory_ids", "[]") or "[]")
            ),
        )


@dataclass(frozen=True, slots=True)
class EntityCandidate:
    """实体匹配候选：记录 + 与查询实体的余弦相似度。"""

    entity: EntityRecord
    similarity: float


class EntityStore:
    def __init__(self, db: Database, config: Config) -> None:
        self.db = db
        self.config = config

    # ------------------------------------------------------------ 查询

    def get(self, entity_id: str) -> EntityRecord | None:
        row = self.db.query_one("SELECT * FROM entities WHERE id = ?", (entity_id,))
        return None if row is None else EntityRecord.from_row(row)

    def get_by_name(self, scope: Scope, canonical_name: str) -> EntityRecord | None:
        clause, params = scope.entity_filter(self.config.entity_scope_level)
        row = self.db.query_one(
            f"SELECT * FROM entities WHERE {clause} AND canonical_name = ?",
            (*params, canonical_name),
        )
        return None if row is None else EntityRecord.from_row(row)

    def list_scoped(self, scope: Scope) -> list[EntityRecord]:
        clause, params = scope.entity_filter(self.config.entity_scope_level)
        rows = self.db.query(f"SELECT * FROM entities WHERE {clause} ORDER BY created_at, id", params)
        return [EntityRecord.from_row(row) for row in rows]

    def candidates(self, scope: Scope, vector: list[float], top_k: int | None = None) -> list[EntityCandidate]:
        """scope 内向量相似度搜索，返回按相似度降序的 top-k（§4.5.3）。"""
        limit = self.config.entity_match_top_k if top_k is None else top_k
        clause, params = scope.entity_filter(self.config.entity_scope_level)
        rows = self.db.query(
            f"SELECT * FROM entities WHERE {clause} AND vector IS NOT NULL", params
        )
        scored = [
            EntityCandidate(entity=EntityRecord.from_row(row), similarity=cosine(vector, decode(row["vector"])))
            for row in rows
        ]
        scored.sort(key=lambda candidate: (-candidate.similarity, candidate.entity.created_at, candidate.entity.id))
        return scored[:limit]

    # ------------------------------------------------------------ 写入

    def create(
        self,
        scope: Scope,
        canonical_name: str,
        entity_type: str,
        vector: list[float],
        memory_id: str,
    ) -> EntityRecord:
        now = utc_now_iso()
        entity_id = f"ent_{_short_id()}"
        self.db.write(
            "INSERT INTO entities (id, canonical_name, entity_type, tenant_id, user_scope, "
            "linked_memory_ids, mention_count, vector, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?)",
            (
                entity_id,
                canonical_name,
                entity_type,
                scope.tenant_id,
                scope.entity_user_scope(self.config.entity_scope_level),
                json.dumps([memory_id], ensure_ascii=False),
                encode(vector),
                now,
                now,
            ),
        )
        vec_index.upsert_entity(self.db, entity_id, scope.tenant_id, vector)
        record = self.get(entity_id)
        if record is None:  # 理论不可达：刚写入即消失说明有并发删除
            raise SchemaValidationError("实体写入后不可读", entity_id=entity_id)
        return record

    def create_or_append(
        self,
        scope: Scope,
        canonical_name: str,
        entity_type: str,
        vector: list[float],
        memory_id: str,
    ) -> tuple[EntityRecord, Literal["created", "appended", "duplicate", "capacity"]]:
        """新建实体；唯一索引冲突（并发同建）时回退为追加链接（ADR-0001 I4）。"""
        try:
            return self.create(scope, canonical_name, entity_type, vector, memory_id), "created"
        except SchemaValidationError:
            existing = self.get_by_name(scope, canonical_name)
            if existing is None:
                raise
            outcome = self.append_link(existing.id, memory_id)
            refreshed = self.get(existing.id) or existing
            return refreshed, ("appended" if outcome == "appended" else outcome)

    def insert_snapshot(
        self,
        *,
        scope: Scope,
        payload: Mapping[str, Any],
        vector: Sequence[float] | None,
        linked_memory_ids: Sequence[str],
        forgotten_memory_ids: Sequence[str] = (),
        conn: Any = None,
    ) -> str | None:
        """按快照 payload 恢复一个实体（DSH 插件说明书 §13.6.2 第 5 步）。

        链接列表由调用方先按当前库内真实存在的记忆 ID 过滤；``mention_count`` 直接取
        有效链接数，避免恢复出一个计数与链接不一致的实体。``conn`` 非空时加入调用方事务。
        """
        if not isinstance(payload, Mapping):
            raise SchemaValidationError("快照实体 payload 必须是对象")
        canonical_name = str(payload.get("canonical_name") or "").strip()
        if not canonical_name:
            raise SchemaValidationError("快照实体缺少 canonical_name")
        entity_type = str(payload.get("entity_type") or "other").strip().lower()
        if entity_type not in ENTITY_TYPES:
            entity_type = "other"  # §4.5.5：枚举外类型收敛，不自由扩展
        entity_id = str(payload.get("id") or f"ent_{_short_id()}")
        linked = _dedupe_ids(linked_memory_ids)
        linked_set = set(linked)
        forgotten = [item for item in _dedupe_ids(forgotten_memory_ids) if item not in linked_set]
        now = utc_now_iso()
        created_at = str(payload.get("created_at") or now)
        updated_at = str(payload.get("updated_at") or now)
        values = (
            entity_id,
            canonical_name,
            entity_type,
            scope.tenant_id,
            scope.entity_user_scope(self.config.entity_scope_level),
            json.dumps(linked, ensure_ascii=False),
            len(linked),
            1 if payload.get("truncated") else 0,
            1 if payload.get("truncated_pending") else 0,
            encode(vector) if vector is not None else None,
            created_at,
            updated_at,
            json.dumps(forgotten, ensure_ascii=False),
        )
        sql = (
            "INSERT INTO entities (id, canonical_name, entity_type, tenant_id, user_scope, "
            "linked_memory_ids, mention_count, truncated, truncated_pending, vector, "
            "created_at, updated_at, forgotten_memory_ids) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING"
        )
        if conn is None:
            changed = self.db.write(sql, values)
        else:
            changed = conn.execute(sql, values).rowcount
        if not changed:
            return None
        if conn is None and vector is not None:
            vec_index.upsert_entity(self.db, entity_id, scope.tenant_id, vector)
        return entity_id

    def merge_links(
        self,
        entity_id: str,
        *,
        linked_memory_ids: Sequence[str],
        forgotten_memory_ids: Sequence[str] = (),
        conn: Any = None,
    ) -> EntityRecord | None:
        """把快照里的链接并入已有实体（保留实体上指向其它作用域记忆的链接）。

        合并是并集而不是覆盖：实体在 tenant 级共享，别的用户/项目的链接不能因为
        一次导入被抹掉。``mention_count`` 按并集后的有效链接数重算。
        """
        record = self.get(entity_id)
        if record is None:
            return None
        linked = _dedupe_ids((*record.linked_memory_ids, *linked_memory_ids))
        linked_set = set(linked)
        forgotten = _dedupe_ids(
            item
            for item in (*record.forgotten_memory_ids, *forgotten_memory_ids)
            if item not in linked_set
        )
        if linked == list(record.linked_memory_ids) and forgotten == list(
            record.forgotten_memory_ids
        ):
            return record
        sql = (
            "UPDATE entities SET linked_memory_ids = ?, forgotten_memory_ids = ?, "
            "mention_count = ?, updated_at = ? WHERE id = ?"
        )
        params = (
            json.dumps(linked, ensure_ascii=False),
            json.dumps(forgotten, ensure_ascii=False),
            len(linked),
            utc_now_iso(),
            entity_id,
        )
        if conn is None:
            self.db.write(sql, params)
        else:
            conn.execute(sql, params)
        return self.get(entity_id)

    def append_link(self, entity_id: str, memory_id: str) -> AppendOutcome:
        """原子追加（同语句内去重、自增、限容），返回实际结果。"""
        cap = self.config.entity_linked_memory_cap
        changed = self.db.write(_APPEND_SQL, (memory_id, utc_now_iso(), entity_id, cap))
        if changed:
            return "appended"

        record = self.get(entity_id)
        if record is None:
            return "missing"
        if memory_id in record.linked_memory_ids:
            return "duplicate"
        # 唯一剩下的原因是容量已满：只打标记，淘汰由维护任务异步执行（组 B 裁决 B4）。
        self.db.write(
            "UPDATE entities SET truncated_pending = 1 WHERE id = ? AND truncated_pending = 0",
            (entity_id,),
        )
        return "capacity"

    def remove_link(self, entity_id: str, memory_id: str) -> bool:
        """移除链接并同步 ``mention_count``（§4.5.4，记忆删除时调用）。"""
        record = self.get(entity_id)
        if record is None or memory_id not in record.linked_memory_ids:
            return False

        remaining = [item for item in record.linked_memory_ids if item != memory_id]
        self.db.write(
            "UPDATE entities SET linked_memory_ids = ?, mention_count = ?, updated_at = ? WHERE id = ?",
            (json.dumps(remaining, ensure_ascii=False), len(remaining), utc_now_iso(), entity_id),
        )
        return True

    # ------------------------------------------------------------ 遗忘链接迁移
    #
    # 三个方法都是**单条 UPDATE**：有效列表删除、已遗忘列表增删、mention_count
    # 增减在同一语句内完成，因此不需要先读后写，也不会被并发的 append_link 覆盖。
    # ``conn`` 非空时加入调用方事务（记忆标记 + 多实体迁移必须同一事务）。

    def forget_link(self, entity_id: str, memory_id: str, *, conn: Any = None) -> LinkMoveOutcome:
        """软删除：有效链接 → 已遗忘链接，计数递减。重复调用返回 ``already_forgotten``。"""
        changed = self._execute(_FORGET_LINK_SQL, (memory_id, utc_now_iso(), entity_id), conn)
        if changed:
            return "moved"
        record = self.get(entity_id)
        if record is not None and memory_id in record.forgotten_memory_ids:
            return "already_forgotten"
        return "absent"

    def restore_link(self, entity_id: str, memory_id: str, *, conn: Any = None) -> RestoreLinkOutcome:
        """恢复：已遗忘链接 → 有效链接，计数加回。重复调用返回 ``already_active``。"""
        changed = self._execute(
            _RESTORE_LINK_SQL,
            (memory_id, utc_now_iso(), entity_id, self.config.entity_linked_memory_cap),
            conn,
        )
        if changed:
            return "restored"
        record = self.get(entity_id)
        if record is not None and memory_id in record.linked_memory_ids:
            return "already_active"
        return "absent"

    def purge_link(self, entity_id: str, memory_id: str, *, conn: Any = None) -> bool:
        """硬删除：从**两个**列表中都移除，有效链接被移除时才递减计数。"""
        return bool(self._execute(_PURGE_LINK_SQL, (memory_id, utc_now_iso(), entity_id), conn))

    def purge_links(
        self, entity_id: str, memory_ids: Sequence[str], *, conn: Any = None
    ) -> int:
        """批量剔除多条记忆链接（快照 replace 导入清场用），返回受影响行数。

        与逐条 ``purge_link`` 相比少一圈往返；``mention_count`` 按过滤后的有效链接数
        一次重算——批量场景下逐条递减既慢又容易和已有计数漂移。
        """
        ids = _dedupe_ids(memory_ids)
        if not ids:
            return 0
        placeholders = ", ".join("?" for _ in ids)
        sql = f"""
        UPDATE entities
           SET linked_memory_ids = COALESCE(
                 (SELECT json_group_array(value) FROM json_each(entities.linked_memory_ids)
                   WHERE value NOT IN ({placeholders})), '[]'),
               forgotten_memory_ids = COALESCE(
                 (SELECT json_group_array(value) FROM json_each(entities.forgotten_memory_ids)
                   WHERE value NOT IN ({placeholders})), '[]'),
               mention_count = (
                 SELECT count(*) FROM json_each(entities.linked_memory_ids)
                  WHERE value NOT IN ({placeholders})),
               updated_at = ?
         WHERE id = ?
           AND (EXISTS (SELECT 1 FROM json_each(entities.linked_memory_ids)
                         WHERE value IN ({placeholders}))
                OR EXISTS (SELECT 1 FROM json_each(entities.forgotten_memory_ids)
                            WHERE value IN ({placeholders})))
        """
        params = (*ids, *ids, *ids, utc_now_iso(), entity_id, *ids, *ids)
        return int(self._execute(sql, params, conn))

    def _execute(self, sql: str, params: tuple[Any, ...], conn: Any) -> int:
        if conn is not None:
            return int(conn.execute(sql, params).rowcount or 0)
        return int(self.db.write(sql, params) or 0)

    def set_vector(self, entity_id: str, vector: list[float]) -> bool:
        """重算实体向量（§10.5 ``reindex_entity`` 的落库部分）。"""
        record = self.get(entity_id)
        if record is None:
            return False
        self.db.write("UPDATE entities SET vector = ?, updated_at = ? WHERE id = ?",
                      (encode(vector), utc_now_iso(), entity_id))
        vec_index.upsert_entity(self.db, entity_id, record.tenant_id, vector)
        return True

    def cleanup_links(self, entity_id: str) -> int:
        """剔除指向已删除记忆的链接（§4.5.4 悬空引用清理），返回移除条数。"""
        record = self.get(entity_id)
        if record is None or not record.linked_memory_ids:
            return 0
        ids = list(record.linked_memory_ids)
        placeholders = ", ".join("?" for _ in ids)
        alive = {
            row["id"]
            for row in self.db.query(f"SELECT id FROM memories WHERE id IN ({placeholders})", tuple(ids))
        }
        remaining = [memory_id for memory_id in ids if memory_id in alive]
        removed = len(ids) - len(remaining)
        if not removed:
            return 0
        self.db.write(
            "UPDATE entities SET linked_memory_ids = ?, mention_count = ?, updated_at = ? WHERE id = ?",
            (json.dumps(remaining, ensure_ascii=False), len(remaining), utc_now_iso(), entity_id),
        )
        return removed

    def evict_overflow(self, entity_id: str, cap: int | None = None) -> int:
        """按 ``created_at`` 淘汰最旧链接（§4.5.4，只淘汰链接不删记忆）。

        由维护任务调用，不在写入路径上做——写入时只打 ``truncated_pending`` 标记（B4）。
        """
        limit = self.config.entity_linked_memory_cap if cap is None else cap
        record = self.get(entity_id)
        if record is None:
            return 0
        ids = list(record.linked_memory_ids)
        if len(ids) <= limit:
            if record.truncated_pending:
                self.db.write(
                    "UPDATE entities SET truncated_pending = 0 WHERE id = ?", (entity_id,)
                )
            return 0

        placeholders = ", ".join("?" for _ in ids)
        rows = self.db.query(
            f"SELECT id, created_at FROM memories WHERE id IN ({placeholders})", tuple(ids)
        )
        created = {row["id"]: row["created_at"] for row in rows}
        # 已不存在的记忆排最前（先淘汰），其余按 created_at 从旧到新
        ordered = sorted(ids, key=lambda memory_id: (memory_id in created, created.get(memory_id, ""), memory_id))
        keep = set(ordered[len(ordered) - limit :])
        remaining = [memory_id for memory_id in ids if memory_id in keep]
        removed = len(ids) - len(remaining)
        self.db.write(
            "UPDATE entities SET linked_memory_ids = ?, mention_count = ?, truncated = 1, "
            "truncated_pending = 0, updated_at = ? WHERE id = ?",
            (json.dumps(remaining, ensure_ascii=False), len(remaining), utc_now_iso(), entity_id),
        )
        return removed

    def entities_linking(self, scope: Scope, memory_id: str) -> list[EntityRecord]:
        """找出链接了指定记忆的实体（记忆删除时的反向清理）。"""
        clause, params = scope.entity_filter(self.config.entity_scope_level)
        rows = self.db.query(
            f"SELECT * FROM entities WHERE {clause} "
            "AND EXISTS (SELECT 1 FROM json_each(entities.linked_memory_ids) WHERE json_each.value = ?)",
            (*params, memory_id),
        )
        return [EntityRecord.from_row(row) for row in rows]

    def entities_referencing(self, scope: Scope, memory_id: str) -> list[EntityRecord]:
        """找出在**有效或已遗忘**任一列表里提到该记忆的实体（硬删除必须两个都清）。"""
        clause, params = scope.entity_filter(self.config.entity_scope_level)
        rows = self.db.query(
            f"SELECT * FROM entities WHERE {clause} AND ("
            "EXISTS (SELECT 1 FROM json_each(entities.linked_memory_ids) WHERE value = ?) OR "
            "EXISTS (SELECT 1 FROM json_each(entities.forgotten_memory_ids) WHERE value = ?))",
            (*params, memory_id, memory_id),
        )
        return [EntityRecord.from_row(row) for row in rows]


def _short_id() -> str:
    return uuid.uuid4().hex[:12]


def _dedupe_ids(values: Sequence[str] | Any) -> list[str]:
    """ID 列表去重并保持首次出现顺序（快照链接的稳定顺序由它保证）。"""
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = str(value)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result
