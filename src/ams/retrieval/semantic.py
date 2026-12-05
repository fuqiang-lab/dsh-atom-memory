"""语义路（说明书 §7.1、§7.1.1）。

``memory_type in (atomic_fact, lesson)`` + 完整 scope 过滤，取 Top-N。

两条执行路径，结果口径一致：

1. sqlite-vec 索引可用且非空 → vec0 KNN（余弦距离，按 ``tenant_id`` 分区）；
2. 索引不可用 / 为空（例如刚切换 embedding 维度还没回填）→ 主表 BLOB + 应用层余弦。

vec0 的 KNN 只能按分区键（``tenant_id``）过滤，剩余 scope 分量与 ``memory_type``
在应用层过滤，因此 KNN 要过采样 ``KNN_OVERSAMPLE`` 倍，避免过滤后不足 N 条。
"""

from __future__ import annotations

from typing import Sequence

from ams.config import Config
from ams.embeddings import EmbeddingProvider, embed_one, memory_text
from ams.retrieval.types import RankedPath
from ams.retrieval.visibility import visible_filter
from ams.scope import Scope
from ams.storage import vec_index
from ams.storage.db import Database
from ams.storage.vectors import cosine, decode

KNN_OVERSAMPLE = 5

RETRIEVABLE_TYPES = ("atomic_fact", "lesson")


def search(
    db: Database,
    config: Config,
    embeddings: EmbeddingProvider,
    scope: Scope,
    query: str,
    top_n: int | None = None,
    *,
    now: str | None = None,
    include_forgotten: bool = False,
) -> RankedPath:
    limit = config.top_n_semantic if top_n is None else top_n
    if limit <= 0 or not query.strip():
        return RankedPath(name="sem", ids=())

    vector = embed_one(embeddings, memory_text(query, config), config.embedding_dim, field="query_vector")

    if vec_index.index_available(db) and vec_index.memory_index_size(db) > 0:
        ids, scores = _search_index(
            db, scope, vector, limit, now=now, include_forgotten=include_forgotten
        )
    else:
        ids, scores = _search_scan(
            db, scope, vector, limit, now=now, include_forgotten=include_forgotten
        )
    return RankedPath(name="sem", ids=tuple(ids), scores=scores)


def _search_index(
    db: Database,
    scope: Scope,
    vector: Sequence[float],
    limit: int,
    *,
    now: str | None = None,
    include_forgotten: bool = False,
) -> tuple[list[str], dict[str, float]]:
    neighbours = vec_index.knn_memories(db, scope.tenant_id, vector, limit * KNN_OVERSAMPLE)
    if not neighbours:
        return [], {}
    clause, params = scope.memory_filter()
    visible, visible_params = visible_filter(now, include_forgotten=include_forgotten)
    placeholders = ", ".join("?" for _ in neighbours)
    type_placeholders = ", ".join("?" for _ in RETRIEVABLE_TYPES)
    rows = db.query(
        f"SELECT id FROM memories WHERE {clause} AND id IN ({placeholders}) "
        f"AND memory_type IN ({type_placeholders}) AND {visible}",
        (*params, *(memory_id for memory_id, _ in neighbours), *RETRIEVABLE_TYPES, *visible_params),
    )
    allowed = {row["id"] for row in rows}
    ids: list[str] = []
    scores: dict[str, float] = {}
    for memory_id, similarity in neighbours:
        if memory_id not in allowed:
            continue
        ids.append(memory_id)
        scores[memory_id] = similarity
        if len(ids) >= limit:
            break
    return ids, scores


def _search_scan(
    db: Database,
    scope: Scope,
    vector: Sequence[float],
    limit: int,
    *,
    now: str | None = None,
    include_forgotten: bool = False,
) -> tuple[list[str], dict[str, float]]:
    clause, params = scope.memory_filter()
    visible, visible_params = visible_filter(now, include_forgotten=include_forgotten)
    type_placeholders = ", ".join("?" for _ in RETRIEVABLE_TYPES)
    rows = db.query(
        f"SELECT id, vector FROM memories WHERE {clause} "
        f"AND memory_type IN ({type_placeholders}) AND vector IS NOT NULL AND {visible}",
        (*params, *RETRIEVABLE_TYPES, *visible_params),
    )
    scored = [(row["id"], cosine(vector, decode(row["vector"]))) for row in rows]
    scored.sort(key=lambda item: (-item[1], item[0]))
    top = scored[:limit]
    return [memory_id for memory_id, _ in top], {memory_id: score for memory_id, score in top}
