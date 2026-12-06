"""BM25 路（说明书 §7.1、组 B 裁决 B2）。

应用层自建倒排索引：数据来自 ``memories.text_lemmatized``（jieba 分词结果），
内存驻留、增量更新、定期全量重建。

作用域是 **filter** 而不是 boost（§14 第 5 条），因此 df / N / 平均长度都在
"当前 scope 命中的文档集"上重算——用全局统计 + 作用域过滤会让同一份文档在不同
租户下拿到不同分数，是可解释性灾难。代价是每次查询扫一遍 scoped 文档，
``doc_count`` 上万后再考虑按租户分片（记录在 ADR I10）。
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

from ams.clock import utc_now_iso
from ams.config import Config
from ams.retrieval.semantic import RETRIEVABLE_TYPES
from ams.retrieval.types import RankedPath
from ams.scope import Scope
from ams.storage.db import Database

K1 = 1.5
B = 0.75


@dataclass(slots=True)
class _Doc:
    tokens: Counter[str]
    length: int
    tenant_id: str
    user_id: str
    agent_id: str
    project_id: str
    memory_type: str
    # 可见性三列：过期会在不改行的情况下"到点"，所以过滤必须发生在查询时，
    # 不能在建索引时就把文档丢掉。
    expires_at: str | None = None
    superseded_by: str | None = None
    forgotten_at: str | None = None

    def visible(self, now: str, include_forgotten: bool) -> bool:
        if include_forgotten:
            return True
        if self.forgotten_at is not None or self.superseded_by is not None:
            return False
        return self.expires_at is None or self.expires_at > now


@dataclass(slots=True)
class Bm25Index:
    """按 scope 重算统计量的 BM25 索引。"""

    config: Config
    _docs: dict[str, _Doc] = field(default_factory=dict)
    _snapshot: tuple = (0, None, 0, 0, 0, None)
    _loaded: bool = False

    # ------------------------------------------------------------ 生命周期

    def ensure_fresh(self, db: Database) -> "Bm25Index":
        """文档集变化（行数或最新 created_at）时全量重建。"""
        snapshot = self._current_snapshot(db)
        if not self._loaded or snapshot != self._snapshot:
            self.rebuild(db)
        return self

    def rebuild(self, db: Database) -> None:
        self._docs.clear()
        placeholders = ", ".join("?" for _ in RETRIEVABLE_TYPES)
        rows = db.query(
            "SELECT id, text_lemmatized, tenant_id, user_id, agent_id, project_id, memory_type, "
            f"expires_at, superseded_by, forgotten_at "
            f"FROM memories WHERE memory_type IN ({placeholders})",
            RETRIEVABLE_TYPES,
        )
        for row in rows:
            self._docs[row["id"]] = _Doc(
                tokens=Counter(row["text_lemmatized"].split()),
                length=len(row["text_lemmatized"].split()),
                tenant_id=row["tenant_id"],
                user_id=row["user_id"],
                agent_id=row["agent_id"],
                project_id=row["project_id"],
                memory_type=row["memory_type"],
                expires_at=row["expires_at"],
                superseded_by=row["superseded_by"],
                forgotten_at=row["forgotten_at"],
            )
        self._snapshot = self._current_snapshot(db)
        self._loaded = True

    def add(
        self,
        memory_id: str,
        text_lemmatized: str,
        scope: Scope,
        memory_type: str = "atomic_fact",
        *,
        expires_at: str | None = None,
        superseded_by: str | None = None,
        forgotten_at: str | None = None,
    ) -> None:
        columns = scope.columns()
        tokens = text_lemmatized.split()
        self._docs[memory_id] = _Doc(
            tokens=Counter(tokens),
            length=len(tokens),
            tenant_id=columns["tenant_id"],
            user_id=columns["user_id"],
            agent_id=columns["agent_id"],
            project_id=columns["project_id"],
            memory_type=memory_type,
            expires_at=expires_at,
            superseded_by=superseded_by,
            forgotten_at=forgotten_at,
        )

    def remove(self, memory_id: str) -> None:
        self._docs.pop(memory_id, None)

    def invalidate(self) -> None:
        self._loaded = False

    # ------------------------------------------------------------ 打分

    def score(
        self,
        scope: Scope,
        query_tokens: Sequence[str],
        *,
        now: str | None = None,
        include_forgotten: bool = False,
    ) -> list[tuple[str, float]]:
        subset = self._scoped(scope, now=now, include_forgotten=include_forgotten)
        if not subset or not query_tokens:
            return []
        total = len(subset)
        average_length = sum(doc.length for doc in subset.values()) / total or 1.0
        # df 只依赖 term、与文档无关：必须在文档循环外算一次，
        # 否则每个文档、每个词都重扫一遍 scoped 文档集，退化成 O(N²·Q)。
        idf_by_term: dict[str, float] = {}
        for term in dict.fromkeys(query_tokens):
            df = sum(1 for other in subset.values() if term in other.tokens)
            idf_by_term[term] = math.log(1 + (total - df + 0.5) / (df + 0.5))
        results: list[tuple[str, float]] = []
        for memory_id, doc in subset.items():
            score = 0.0
            for term in query_tokens:
                frequency = doc.tokens.get(term, 0)
                if not frequency:
                    continue
                denominator = frequency + K1 * (1 - B + B * doc.length / average_length)
                score += idf_by_term[term] * frequency * (K1 + 1) / denominator
            if score > 0.0:
                results.append((memory_id, score))
        results.sort(key=lambda item: (-item[1], item[0]))
        return results

    def search(
        self,
        db: Database,
        scope: Scope,
        query_tokens: Sequence[str],
        top_n: int | None = None,
        *,
        now: str | None = None,
        include_forgotten: bool = False,
    ) -> RankedPath:
        limit = self.config.top_n_bm25 if top_n is None else top_n
        self.ensure_fresh(db)
        if limit <= 0:
            return RankedPath(name="bm25", ids=())
        scored = self.score(
            scope, query_tokens, now=now, include_forgotten=include_forgotten
        )[:limit]
        return RankedPath(
            name="bm25",
            ids=tuple(memory_id for memory_id, _ in scored),
            scores={memory_id: score for memory_id, score in scored},
        )

    # ------------------------------------------------------------ 内部

    def _scoped(
        self,
        scope: Scope,
        *,
        now: str | None = None,
        include_forgotten: bool = False,
    ) -> dict[str, _Doc]:
        columns = scope.columns()
        moment = now or utc_now_iso()
        return {
            memory_id: doc
            for memory_id, doc in self._docs.items()
            if doc.memory_type in RETRIEVABLE_TYPES
            and doc.tenant_id == columns["tenant_id"]
            and doc.user_id == columns["user_id"]
            and doc.agent_id == columns["agent_id"]
            and doc.project_id == columns["project_id"]
            and doc.visible(moment, include_forgotten)
        }

    @staticmethod
    def _current_snapshot(db: Database) -> tuple[int, str | None, int, int, int, str | None]:
        """文档集指纹：行数、最新创建时间、三种"不可见"状态的计数与最晚过期时间。

        遗忘会**改写已有行**而不改变行数，只用 ``count(*)`` 会让内存索引停留在
        "这些记忆仍然可见"的旧状态上；把三个状态计数纳入指纹，任何遗忘/恢复都会
        在下次检索时触发重建。``expires_at`` 的取值也进指纹：改过期时间同样要重建。
        """
        placeholders = ", ".join("?" for _ in RETRIEVABLE_TYPES)
        row = db.query_one(
            "SELECT count(*) AS total, max(created_at) AS latest, "
            "sum(forgotten_at IS NOT NULL) AS forgotten, "
            "sum(superseded_by IS NOT NULL) AS superseded, "
            "sum(expires_at IS NOT NULL) AS expiring, "
            f"max(expires_at) AS latest_expiry "
            f"FROM memories WHERE memory_type IN ({placeholders})",
            RETRIEVABLE_TYPES,
        )
        if row is None:
            return (0, None, 0, 0, 0, None)
        return (
            int(row["total"]),
            row["latest"],
            int(row["forgotten"] or 0),
            int(row["superseded"] or 0),
            int(row["expiring"] or 0),
            row["latest_expiry"],
        )


def tokens_of(text: str) -> list[str]:
    """查询侧分词：与写入侧共用 lemmatize 的口径。"""
    from ams.text.tokenize import tokens

    return tokens(text)

