"""实体路（说明书 §7.1.1、§4.5.4）。

    score_ent(d) = Σ_{e ∈ M_ents, d ∈ e.links} sim(q, e) × idf(e)
    idf(e)       = log(N / (1 + mention_count(e)))，N 为实体总数

要点：
- ``sim(q, e)`` 是**查询实体对匹配实体**的余弦（组 D 裁决 D2），不是查询原文对实体向量；
- idf 让"稀有但精确"的实体获得更高权重，防止高频实体用同质候选挤压语义精度；
- 实体链接是租户内共享的，主集合记忆有完整 scope，所以返回前要按 scope + memory_type
  再校验一次；链接指向已删除记忆时剔除并上报 ``dangling_ids``（§4.5.4）。
"""

from __future__ import annotations

import math
from typing import Sequence

from ams.config import Config
from ams.embeddings import EmbeddingProvider, embed_one, entity_text
from ams.entities.extract import EntityMention
from ams.entities.store import EntityStore
from ams.retrieval.semantic import RETRIEVABLE_TYPES
from ams.retrieval.types import RankedPath
from ams.scope import Scope
from ams.storage.db import Database

# §12.1：相似度恰好等于阈值时视为命中。
_THRESHOLD_EPSILON = 1e-9


def search(
    db: Database,
    config: Config,
    embeddings: EmbeddingProvider,
    scope: Scope,
    query_entities: Sequence[EntityMention],
    top_n: int | None = None,
) -> RankedPath:
    limit = config.top_n_entity if top_n is None else top_n
    if limit <= 0 or not query_entities:
        return RankedPath(name="ent", ids=())

    store = EntityStore(db, config)
    matched = _match_entities(store, config, embeddings, scope, query_entities)
    if not matched:
        return RankedPath(name="ent", ids=())

    total_entities = _entity_count(db, config, scope)
    scores: dict[str, float] = {}
    for entity, similarity in matched.values():
        weight = _idf(total_entities, entity.mention_count) if config.entity_idf_enabled else 1.0
        if weight <= 0.0:
            continue
        contribution = similarity * weight
        for memory_id in entity.linked_memory_ids:
            scores[memory_id] = scores.get(memory_id, 0.0) + contribution
    if not scores:
        return RankedPath(name="ent", ids=())

    candidate_ids = sorted(scores, key=lambda memory_id: (-scores[memory_id], memory_id))
    allowed, dangling = _split_existing(db, scope, candidate_ids)
    ordered = [memory_id for memory_id in candidate_ids if memory_id in allowed][:limit]
    return RankedPath(
        name="ent",
        ids=tuple(ordered),
        scores={memory_id: scores[memory_id] for memory_id in ordered},
        dangling_ids=tuple(dangling),
    )


def _match_entities(
    store: EntityStore,
    config: Config,
    embeddings: EmbeddingProvider,
    scope: Scope,
    query_entities: Sequence[EntityMention],
) -> dict[str, tuple[object, float]]:
    """查询实体 → 匹配实体，同一实体在多个查询实体下命中时取最大相似度。"""
    matched: dict[str, tuple[object, float]] = {}
    for mention in query_entities:
        text = entity_text(mention.canonical_name, mention.entity_type, config)
        vector = embed_one(embeddings, text, config.embedding_dim, field="query_entity_vector")
        for candidate in store.candidates(scope, vector):
            if candidate.similarity + _THRESHOLD_EPSILON < config.entity_match_threshold:
                continue
            current = matched.get(candidate.entity.id)
            if current is None or candidate.similarity > current[1]:
                matched[candidate.entity.id] = (candidate.entity, candidate.similarity)
    return matched


def _idf(total_entities: int, mention_count: int) -> float:
    """idf 下限截到 0：极小语料下 log(N/(1+mc)) 会变负，负权重会把排名整体翻过来。"""
    if total_entities <= 0:
        return 0.0
    return max(0.0, math.log(total_entities / (1 + max(0, mention_count))))


def _entity_count(db: Database, config: Config, scope: Scope) -> int:
    clause, params = scope.entity_filter(config.entity_scope_level)
    return int(db.scalar(f"SELECT count(*) FROM entities WHERE {clause}", params) or 0)


def _split_existing(
    db: Database, scope: Scope, candidate_ids: Sequence[str]
) -> tuple[set[str], list[str]]:
    """把候选分成"当前 scope 内可返回"与"本租户内已不存在的悬空引用"。

    两个集合的口径不同，别混用：

    - **可返回**：完整 scope + 可检索 ``memory_type``；
    - **悬空**：只按 ``tenant_id`` 门控判断"行是否还在"。悬空判定必须带租户门控
      （§4.5.6）——不带的话，另一个租户里同 ID 的记忆会把本租户的悬空引用静默洗白。
      跨 user/project 但同租户的记忆**不算悬空**：它在 scope 之外，被过滤掉是作用域
      语义，不是数据损坏。
    """
    if not candidate_ids:
        return set(), []
    placeholders = ", ".join("?" for _ in candidate_ids)
    existing = {
        row["id"]
        for row in db.query(
            f"SELECT id FROM memories WHERE tenant_id = ? AND id IN ({placeholders})",
            (scope.tenant_id, *candidate_ids),
        )
    }
    dangling = [memory_id for memory_id in candidate_ids if memory_id not in existing]

    clause, params = scope.memory_filter()
    type_placeholders = ", ".join("?" for _ in RETRIEVABLE_TYPES)
    rows = db.query(
        f"SELECT id FROM memories WHERE {clause} AND id IN ({placeholders}) "
        f"AND memory_type IN ({type_placeholders})",
        (*params, *candidate_ids, *RETRIEVABLE_TYPES),
    )
    return {row["id"] for row in rows}, dangling
