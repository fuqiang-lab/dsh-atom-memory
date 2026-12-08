"""L5 retrieval: recall -> fuse -> (expand) -> prune.

Four recall paths run over the *same* connection inside one statement, not on four
threads. This is the part of the design that is easiest to get wrong in the obvious
way: SQLite serialises a single connection, so a thread pool buys contention, not
parallelism. What actually shortens latency is sharing one transaction and one page
cache across the paths, which happens automatically here.

Scoring:

* each path returns ranks, and RRF (reciprocal rank fusion, ``k = 60``) merges them —
  rank-based, because BM25 scores, cosine similarities and entity overlap counts are
  not on a comparable scale and normalising them per query is a per-query calibration
  problem nobody can verify;
* a single path may be silently empty (no embedder, a query with no known entity), and
  RRF degrades gracefully where a weighted sum needs the weights re-tuned.

Fencing is applied *before* ranking, inside each path's SQL. Post-filtering a KNN
result under-fills the candidate set, which looks like "the memory has no answer"
rather than "the fence excluded it".

Deep path adds one hop of typed edge expansion. It is a separate method on purpose:
the design's exit gate is whether expansion beats the flat path, and that comparison
only exists if the flat path can be measured on its own.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Sequence

from ams.models.fact import Fact
from ams.store import FactStore
from ams.text import to_fts_query

logger = logging.getLogger(__name__)

RRF_K = 60
# Minimum cosine similarity for a vector hit to vote at all. KNN always returns its k
# nearest neighbours, however far away they are, so without a floor the vector path
# injects unrelated facts into every query's candidate set and RRF rewards them for it.
# 0.2 is deliberately low: this is a noise gate, not a quality bar, and the fused ranker
# decides relevance.
VECTOR_SIMILARITY_FLOOR = 0.2
# Edge types worth walking. ``contradicts`` is excluded from expansion on purpose: a
# contradiction is surfaced with the retrieved fact as a co-presented alternative, not
# smuggled in as supporting context.
EXPANDABLE_EDGES = ("refines", "supports", "depends_on", "before", "same_entity")


@dataclass(frozen=True, slots=True)
class Hit:
    """One retrieved fact with the provenance of its score."""

    fact_id: str
    score: float
    paths: tuple[str, ...]
    rank: int = 0
    fact: Fact | None = None
    expanded_from: str | None = None

    def with_fact(self, fact: Fact) -> Hit:
        """Return a copy carrying the loaded fact; ``Hit`` is frozen on purpose."""
        return Hit(
            fact_id=self.fact_id,
            score=self.score,
            paths=self.paths,
            rank=self.rank,
            fact=fact,
            expanded_from=self.expanded_from,
        )


@dataclass(slots=True)
class RetrievalResult:
    query: str
    hits: list[Hit]
    elapsed_ms: float
    path_sizes: dict[str, int] = field(default_factory=dict)
    degraded: tuple[str, ...] = ()
    tombstones: tuple[str, ...] = ()


class Retriever:
    """Read path over the L3 indexes plus the fact table."""

    def __init__(self, store: FactStore, indexer=None) -> None:
        self.store = store
        self.db = store.db
        self.indexer = indexer

    # ------------------------------------------------------------------ query

    def search(
        self,
        query: str,
        *,
        project_id: str | None = None,
        limit: int = 10,
        depth: int = 0,
        expand: int = 0,
        now: str | None = None,
        entity_anchors: Sequence[str] = (),
        include_superseded: bool = False,
    ) -> RetrievalResult:
        """Run the pipeline.

        ``depth=0`` is the fast path (recall -> fuse -> prune); ``depth>=1`` adds edge
        expansion between fuse and prune. ``expand`` bounds how many seeds are expanded
        and is deliberately small: expansion is a precision risk, not a recall fix.
        """
        started = time.perf_counter()
        now = now or _now()
        if not query or not query.strip():
            # A blank query has no answer. The vector path in particular would happily
            # return arbitrary nearest neighbours for an empty embedding, which reads
            # as confident nonsense rather than as "you asked nothing".
            return RetrievalResult(query=query, hits=[], elapsed_ms=(time.perf_counter() - started) * 1000.0)
        candidate_limit = max(limit * 5, 50)

        ranking = self._recall(query, project_id=project_id, limit=candidate_limit,
                               entity_anchors=entity_anchors)
        fused = _rrf(ranking)
        path_sizes = {name: len(hits) for name, hits in ranking.items()}

        expanded: dict[str, Hit] = {}
        if depth > 0 and fused:
            expanded = self._expand(fused, limit=expand or 5, project_id=project_id,
                                    now=now, blocked=set(fused))

        ordered = self._prune(fused, project_id=project_id, now=now, limit=limit,
                              include_superseded=include_superseded)
        if expanded:
            ordered = self._merge_expanded(ordered, expanded, limit=limit)

        degraded = ()
        if self.indexer is None or self.indexer.embedder is None:
            degraded = ("vector",)
        tombstones = self._tombstone_notices(fused, project_id=project_id, limit=5)
        elapsed = (time.perf_counter() - started) * 1000.0
        return RetrievalResult(
            query=query,
            hits=ordered,
            elapsed_ms=elapsed,
            path_sizes=path_sizes,
            degraded=degraded,
            tombstones=tombstones,
        )

    # ---------------------------------------------------------------- recall

    def _recall(
        self,
        query: str,
        *,
        project_id: str | None,
        limit: int,
        entity_anchors: Sequence[str],
    ) -> dict[str, list[str]]:
        """Collect one ranked id list per path. A failing path contributes nothing."""
        ranking: dict[str, list[str]] = {}
        indexer = self.indexer

        if indexer is not None:
            expression = to_fts_query(query)
            if expression:
                ranking["fts"] = [
                    fact_id
                    for fact_id, _ in indexer.search_fts(
                        expression, project_id=project_id, limit=limit
                    )
                ]
            anchors = list(entity_anchors) or [query]
            entities = [
                fact_id
                for fact_id, _ in indexer.search_entities(
                    anchors, project_id=project_id, limit=limit
                )
            ]
            if entities:
                ranking["entity"] = entities
            vectors = self._recall_vector(query, project_id=project_id, limit=limit)
            if vectors:
                ranking["vector"] = vectors
        ranking["slot"] = self._recall_by_slot(query, project_id=project_id, limit=limit)
        return {name: ids for name, ids in ranking.items() if ids}

    def _recall_vector(
        self, query: str, *, project_id: str | None, limit: int
    ) -> list[str]:
        """Semantic recall. Absent embedder means this path simply does not vote.

Hits below ``VECTOR_SIMILARITY_FLOOR`` are dropped. vec0 turns the similarity into
``1 / (1 + L2)``, so 0.2 corresponds to L2 ≈ 4 — anything closer than that is a genuine
vector-space neighbour, anything further is a KNN artefact.
        """
        indexer = self.indexer
        if indexer is None or indexer.embedder is None:
            return []
        try:
            embedding = indexer.embedder([query])[0]
        except Exception as exc:
            logger.warning("query embedding failed: %s", exc)
            return []
        return [
            fact_id
            for fact_id, similarity in indexer.search_vector(
                embedding, project_id=project_id, limit=limit
            )
            if similarity >= VECTOR_SIMILARITY_FLOOR
        ]

    def _recall_by_slot(
        self, query: str, *, project_id: str | None, limit: int
    ) -> list[str]:
        """Slot-path recall: substring match over the normalised slots.

        This is the path that still works when the FTS index is stale or the embedder
        is absent, so it doubles as the degraded-mode fallback. It matches the *slots*
        rather than the statement because slots are already normalised, which makes a
        query like "GRPC 调度器" hit facts phrased differently.
        """
        from ams.dedup import normalize_slot

        needle = normalize_slot(query)
        if not needle:
            return []
        like = f"%{needle}%"
        sql = (
            "SELECT id FROM facts WHERE (subject_norm LIKE ? OR object_norm LIKE ?"
            " OR predicate_norm LIKE ?)"
            + (" AND project_id = ?" if project_id is not None else "")
            + " ORDER BY confidence DESC LIMIT ?"
        )
        params: list[object] = [like, like, like]
        if project_id is not None:
            params.append(project_id)
        params.append(limit)
        rows = self.db.connection.execute(sql, params).fetchall()
        return [row["id"] for row in rows]

    # -------------------------------------------------------------- expansion

    def _expand(
        self,
        seeds: dict[str, Hit],
        *,
        limit: int,
        project_id: str | None,
        now: str,
        blocked: set[str],
    ) -> dict[str, Hit]:
        """One hop along whitelisted edges from the top seeds.

        Seed order is score order, so the budget goes to the best anchors.
        """
        seed_ids = list(seeds)[:limit]
        if not seed_ids:
            return {}
        placeholders = ",".join("?" for _ in seed_ids)
        types = ",".join("?" for _ in EXPANDABLE_EDGES)
        # The fence is checked on the *target* fact's project, not on the edge's. An
        # edge records the project it was created in, which is the source's; a
        # cross-project edge therefore passes an edge-level filter and leaks the
        # foreign fact into a fenced query.
        sql = (
            "SELECT e.src_fact, e.dst_fact, e.etype FROM edges e"
            " JOIN facts f ON f.id = e.dst_fact"
            f" WHERE e.src_fact IN ({placeholders}) AND e.etype IN ({types})"
            " AND e.state = 'active'"
            " AND f.lifecycle = 'active' AND f.validity = 'valid'"
            " AND f.visibility = 'normal'"
        )
        params: list[object] = [*seed_ids, *EXPANDABLE_EDGES]
        if project_id is not None:
            sql += " AND f.project_id = ?"
            params.append(project_id)
        rows = self.db.connection.execute(sql, params).fetchall()

        found: dict[str, Hit] = {}
        for row in rows:
            neighbour = row["dst_fact"]
            if neighbour in blocked or neighbour in found:
                continue
            found[neighbour] = Hit(
                fact_id=neighbour,
                # Expansion only ever *adds* below the seeds: it discounts, it never
                # outranks a direct match. A neighbour that outranks its seed means the
                # graph is overriding the query.
                score=seeds[row["src_fact"]].score * 0.5,
                paths=(f"edge:{row['etype']}",),
                expanded_from=row["src_fact"],
            )
        return found

    def _merge_expanded(
        self, ordered: list[Hit], expanded: dict[str, Hit], *, limit: int
    ) -> list[Hit]:
        """Merge expanded neighbours into the ranked list, with facts loaded.

        Expansion produces ids only, so the fact rows are fetched here. Returning a
        ``Hit`` with ``fact=None`` would push an unrenderable entry into the caller's
        context pack — the contract of ``RetrievalResult.hits`` is that every hit
        carries its fact.
        """
        candidates: list[Hit] = list(ordered)
        for hit in expanded.values():
            fact = hit.fact or self.store.get(hit.fact_id)
            if fact is None:
                continue
            from ams.models.fact import Lifecycle, Validity, Visibility

            if not (
                fact.lifecycle is Lifecycle.ACTIVE
                and fact.validity is Validity.VALID
                and fact.visibility is Visibility.NORMAL
            ):
                continue
            candidates.append(hit.with_fact(fact))
        candidates.sort(key=lambda hit: hit.score, reverse=True)
        return [
            Hit(
                fact_id=hit.fact_id,
                score=hit.score,
                paths=hit.paths,
                rank=rank,
                fact=hit.fact,
                expanded_from=hit.expanded_from,
            )
            for rank, hit in enumerate(candidates[:limit], start=1)
        ]

    # ------------------------------------------------------------------ prune

    def _prune(
        self,
        fused: dict[str, Hit],
        *,
        project_id: str | None,
        now: str,
        limit: int,
        include_superseded: bool,
    ) -> list[Hit]:
        """Apply state rules, load facts, and cut to ``limit``.

        State is checked in Python against the fact rows rather than in SQL during
        recall, because the dominated edge cases (superseded chains, expiry) are
        derived values — filtering them into four separate SQL paths would duplicate
        that logic four times.
        """
        from ams.models.fact import Lifecycle, Validity, Visibility

        results: list[Hit] = []
        for fact_id, hit in fused.items():
            fact = self.store.get(fact_id)
            if fact is None:
                continue
            if not fact.is_active(now):
                if include_superseded and fact.lifecycle is Lifecycle.ACTIVE and (
                    fact.validity is Validity.SUPERSEDED
                ):
                    # Superseded facts may be recalled as history, never as primary
                    # evidence: they are explicitly demoted below every valid hit.
                    hit = Hit(
                        fact_id=hit.fact_id,
                        score=hit.score * 0.25,
                        paths=(*hit.paths, "superseded"),
                        fact=fact,
                    )
                    results.append(hit)
                continue
            if fact.visibility is not Visibility.NORMAL:
                continue
            results.append(hit.with_fact(fact))

        results.sort(key=lambda hit: hit.score, reverse=True)
        return [
            Hit(
                fact_id=hit.fact_id,
                score=hit.score,
                paths=hit.paths,
                rank=rank,
                fact=hit.fact,
                expanded_from=hit.expanded_from,
            )
            for rank, hit in enumerate(results[:limit], start=1)
        ]

    def _tombstone_notices(
        self, fused: dict[str, Hit], *, project_id: str | None, limit: int
    ) -> tuple[str, ...]:
        """Tombstoned facts are *visible as removals*, never as content.

        A silently dropped tombstone makes a deleted memory indistinguishable from a
        memory that was never written, which hides the deletion from the user.
        """
        from ams.models.fact import Visibility

        notices: list[str] = []
        for fact_id in list(fused)[:50]:
            fact = self.store.get(fact_id)
            if fact is None or fact.visibility is not Visibility.TOMBSTONED:
                continue
            notices.append(fact_id)
            if len(notices) >= limit:
                break
        return tuple(notices)


def _rrf(ranking: dict[str, list[str]], *, k: int = RRF_K) -> dict[str, Hit]:
    """Reciprocal rank fusion.

    ``score = sum over paths of 1 / (k + rank)``. Rank-based, so a path with a
    different score scale cannot dominate by accident.
    """
    scores: dict[str, float] = defaultdict(float)
    paths: dict[str, list[str]] = defaultdict(list)
    for name, ids in ranking.items():
        for rank, fact_id in enumerate(ids, start=1):
            scores[fact_id] += 1.0 / (k + rank)
            paths[fact_id].append(name)
    fused = {
        fact_id: Hit(fact_id=fact_id, score=score, paths=tuple(paths[fact_id]))
        for fact_id, score in scores.items()
    }
    return dict(sorted(fused.items(), key=lambda item: item[1].score, reverse=True))


def _now() -> str:
    from ams.store import now_iso

    return now_iso()