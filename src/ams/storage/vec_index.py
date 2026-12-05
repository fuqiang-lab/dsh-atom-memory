"""sqlite-vec 索引的读写与回填（说明书 §9.2、§7.1、组 B 裁决 B1）。

索引只是 ``memories.vector`` / ``entities.vector`` 的派生结构：

- 写入路径同步 upsert，删除路径同步删除；
- ``rebuild`` 从 BLOB 列回填，用于维度变化、表结构升级、索引丢失后的恢复；
- vec0 的 KNN 只能按 partition key（此处为 ``tenant_id``）过滤，其余 scope 分量与
  ``memory_type`` 由调用方过采样后应用层过滤（ADR 待补：I7）。
"""

from __future__ import annotations

from typing import Sequence

from ams.config import Config
from ams.storage.db import Database
from ams.storage.vectors import decode, distance_to_similarity, encode, as_vec_literal

VEC_MEMORIES = "vec_memories"
VEC_ENTITIES = "vec_entities"


def index_available(db: Database) -> bool:
    return db.vec_enabled and db.scalar("SELECT 1 FROM sqlite_master WHERE name = ?", (VEC_MEMORIES,)) is not None


def memory_index_size(db: Database) -> int:
    if not index_available(db):
        return 0
    return int(db.scalar(f"SELECT count(*) FROM {VEC_MEMORIES}") or 0)


def entity_index_size(db: Database) -> int:
    if not index_available(db):
        return 0
    return int(db.scalar(f"SELECT count(*) FROM {VEC_ENTITIES}") or 0)


def upsert_memory(db: Database, memory_id: str, tenant_id: str, vector: Sequence[float]) -> None:
    _upsert(db, VEC_MEMORIES, "memory_id", memory_id, tenant_id, vector)


def upsert_entity(db: Database, entity_id: str, tenant_id: str, vector: Sequence[float]) -> None:
    _upsert(db, VEC_ENTITIES, "entity_id", entity_id, tenant_id, vector)


def delete_memory(db: Database, memory_id: str) -> None:
    _delete(db, VEC_MEMORIES, "memory_id", memory_id)


def delete_entity(db: Database, entity_id: str) -> None:
    _delete(db, VEC_ENTITIES, "entity_id", entity_id)


def knn_memories(
    db: Database, tenant_id: str, vector: Sequence[float], k: int
) -> list[tuple[str, float]]:
    """返回 ``[(memory_id, 余弦相似度)]``，按相似度降序。"""
    return _knn(db, VEC_MEMORIES, "memory_id", tenant_id, vector, k)


def knn_entities(
    db: Database, tenant_id: str, vector: Sequence[float], k: int
) -> list[tuple[str, float]]:
    return _knn(db, VEC_ENTITIES, "entity_id", tenant_id, vector, k)


def rebuild(db: Database, config: Config) -> dict[str, int]:
    """从主表 BLOB 回填两个索引，返回各自写入条数。"""
    if not index_available(db):
        return {VEC_MEMORIES: 0, VEC_ENTITIES: 0}
    for table in (VEC_MEMORIES, VEC_ENTITIES):
        db.conn.execute(f"DELETE FROM {table}")

    memory_rows = db.query("SELECT id, tenant_id, vector FROM memories WHERE vector IS NOT NULL")
    with db.transaction() as conn:
        for row in memory_rows:
            conn.execute(
                f"INSERT INTO {VEC_MEMORIES}(memory_id, embedding, tenant_id) VALUES (?, ?, ?)",
                (row["id"], as_vec_literal(decode(row["vector"])), row["tenant_id"]),
            )

    entity_rows = db.query("SELECT id, tenant_id, vector FROM entities WHERE vector IS NOT NULL")
    with db.transaction() as conn:
        for row in entity_rows:
            conn.execute(
                f"INSERT INTO {VEC_ENTITIES}(entity_id, embedding, tenant_id) VALUES (?, ?, ?)",
                (row["id"], as_vec_literal(decode(row["vector"])), row["tenant_id"]),
            )
    db.vector_index_rebuilt = False
    return {VEC_MEMORIES: len(memory_rows), VEC_ENTITIES: len(entity_rows)}


# ------------------------------------------------------------------ 内部

def _upsert(
    db: Database,
    table: str,
    key_column: str,
    row_id: str,
    tenant_id: str,
    vector: Sequence[float],
) -> None:
    if not index_available(db):
        return
    # vec0 没有 UPSERT：同一事务里先删后插，避免出现两条同键记录。
    with db.transaction() as conn:
        conn.execute(f"DELETE FROM {table} WHERE {key_column} = ?", (row_id,))
        conn.execute(
            f"INSERT INTO {table}({key_column}, embedding, tenant_id) VALUES (?, ?, ?)",
            (row_id, as_vec_literal(vector), tenant_id),
        )


def _delete(db: Database, table: str, key_column: str, row_id: str) -> None:
    if not index_available(db):
        return
    db.write(f"DELETE FROM {table} WHERE {key_column} = ?", (row_id,))


def _knn(
    db: Database,
    table: str,
    key_column: str,
    tenant_id: str,
    vector: Sequence[float],
    k: int,
) -> list[tuple[str, float]]:
    if not index_available(db) or k <= 0:
        return []
    rows = db.query(
        f"SELECT {key_column} AS id, distance FROM {table} "
        "WHERE embedding MATCH ? AND k = ? AND tenant_id = ?",
        (as_vec_literal(vector), k, tenant_id),
    )
    return [(row["id"], distance_to_similarity(row["distance"])) for row in rows]


def encode_index_vector(vector: Sequence[float]) -> bytes:
    """索引表与 BLOB 列使用同一份 float32 编码，便于二者互校。"""
    return encode(vector)
