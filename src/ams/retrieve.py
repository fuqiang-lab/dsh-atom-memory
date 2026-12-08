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

from ams.models.fact import Fact, Visibility
from ams.store import FactStore
from ams.text import query_tokens, to_fts_query
from ams.views import ViewKind, check, rebuild
from ams.views import by_kind as views_of_kind

logger = logging.getLogger(__name__)

RRF_K = 60
# Rank, in RRF units, at which an expanded neighbour is placed.
#
# Expansion evidence has a fixed value: a neighbour is *one graph hop* from something
# the query matched, which is real but weaker than any lexical or semantic match. So it
# earns a fixed RRF contribution rather than a fraction of its seed's.
#
# Two earlier formulas were wrong in instructive ways. Multiplying the seed score by a
# constant made the neighbour's rank depend on how many paths matched its *seed*.
# Deriving it from the seed's own rank (`1/(1/seed - k + penalty)`) made it depend on
# how deep in the candidate list the seed sat — with a 60-item candidate pool, expansion
# scored below every direct hit and lifted nothing, while the graph was in fact
# recovering 99% of the misses. A fixed unit is the honest statement: the graph hop is
# worth one slot, not a fraction of a slot.
EXPANSION_RANK = 8
# Cap on how many graph paths may contribute to one neighbour's score. Without it a hub
# anchor could vote a neighbour into the top 10 by sheer connectivity, which is not
# evidence of relevance to this query.
MAX_EXPANSION_VOTES = 3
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
# ``maps_to`` is the only cross-project edge type (§8). It stays out of the default set and
# is admitted only through ``search(cross_project=True)``, which is what "explicitly
# authorised" has to mean if the default is going to hold.
CROSS_PROJECT_EDGES = ("maps_to",)
# How many unresolved disagreements to surface with an answer. Small on purpose: this is a
# notice attached to the result, not a second ranked list.
CONTRADICTION_NOTICES = 8
# §6's node budget for expansion. Truncation is the specified behaviour when the budget
# runs out; a timeout would leave the caller unable to tell "nothing more" from "gave up".
NODE_BUDGET = 50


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


@dataclass(frozen=True, slots=True)
class Contradiction:
    """Two facts that disagree, presented together and never arbitrated.

    Invariant 5 has two halves and only the first was implemented: a contradiction is
    recorded as an edge and never resolved. The second half is that it is *surfaced* — a
    reader who retrieves one side must be able to see the other, or the system silently
    picks a winner by returning whichever fact ranked higher.

    Deliberately not scored, ranked or resolved: there is no ``preferred`` field, because
    the moment this type can express a winner, some caller will use it.
    """

    fact_id: str
    other_id: str
    statement: str
    other_statement: str

    def as_dict(self) -> dict[str, str]:
        return {
            "fact_id": self.fact_id,
            "other_id": self.other_id,
            "statement": self.statement,
            "other_statement": self.other_statement,
        }


@dataclass(slots=True)
class RetrievalResult:
    query: str
    hits: list[Hit]
    elapsed_ms: float
    path_sizes: dict[str, int] = field(default_factory=dict)
    degraded: tuple[str, ...] = ()
    tombstones: tuple[str, ...] = ()

    # L4 reflection telemetry (§7, §9). ``views_due`` counts the stored views whose slot
    # matched the query — those are answers a reflection layer already had an opinion
    # about. ``view_hit`` says whether one of them could be served. The gap between the two
    # is 查询降级率, which cannot be computed without both counters, and is the reason they
    # are per-result rather than a global gauge.
    view_id: str | None = None
    view_kind: str | None = None
    views_due: int = 0
    view_states: tuple[str, ...] = ()
    view_facts: tuple[str, ...] = ()
    view_rebuilt: bool = False

    #: Unresolved disagreements touching the returned facts (invariant 5, second half).
    contradictions: tuple[Contradiction, ...] = ()

    @property
    def view_hit(self) -> bool:
        return self.view_id is not None


def degradation_rate(results: Sequence[RetrievalResult]) -> float:
    """§9's 查询降级率: of the queries a view could have answered, how many went live.

    The denominator is queries with ``views_due > 0``, not all queries. A query no view
    claims was never going to be answered from memory, so counting it as degraded would
    make the metric rise by asking more unrelated questions — and a metric that improves
    when you ask worse questions is worse than no metric.
    """
    due = [result for result in results if result.views_due]
    if not due:
        return 0.0
    return sum(1 for result in due if not result.view_hit) / len(due)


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
        project_id: str | None,
        *,
        limit: int = 10,
        depth: int = 0,
        expand: int = 0,
        now: str | None = None,
        entity_anchors: Sequence[str] = (),
        include_superseded: bool = False,
        use_views: bool = True,
        rebuild_views: bool = False,
        cross_project: bool = False,
    ) -> RetrievalResult:
        """Run the pipeline.

        ``project_id`` has no default, and that is invariant 4 talking: the project is the
        *default* fence, so a caller who forgets it must get a ``TypeError`` rather than a
        result set drawn from every project. ``None`` still means "no fence", but it now has
        to be written down — an unfenced search is a decision, not an omission. The design
        (§8) reserves that case for an explicit cross-project query, which is also why
        ``maps_to`` is absent from ``EXPANDABLE_EDGES``: the only cross-project edge type is
        not walked unless someone asks for it by name.

        ``depth=0`` is the fast path (recall -> fuse -> prune); ``depth>=1`` adds edge
        expansion between fuse and prune. ``expand`` bounds how many seeds are expanded
        and is deliberately small: expansion is a precision risk, not a recall fix.

        ``use_views`` adds L4 as a fifth recall path: a stored view whose slot the query
        names contributes its evidence facts. It is one channel among five rather than a
        short-circuit, because a view says "these facts are what this project learned about
        this subject" — which is strong evidence of relevance but not proof that the query
        wanted the lesson rather than a specific fact. ``rebuild_views`` lets the live path
        rerun an expired induction (§7 grants it that right), off by default because a read
        should not write unless the caller means it.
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
        views = (
            self._recall_views(
                query,
                project_id=project_id,
                now=now,
                limit=candidate_limit,
                rebuild_views=rebuild_views,
            )
            if use_views
            else _ViewRecall()
        )
        if views.fact_ids:
            ranking["view"] = views.fact_ids
        fused = _rrf(ranking)
        path_sizes = {name: len(hits) for name, hits in ranking.items()}

        expanded: dict[str, Hit] = {}
        if depth > 0 and fused:
            expanded = self._expand(fused, limit=expand or 5, project_id=project_id,
                                    now=now, blocked=set(fused), cross_project=cross_project)

        # Expand first, prune once. Pruning the flat candidates to ``limit`` before
        # merging expansion truncates the direct hits to exactly the result size, so an
        # expanded neighbour can only ever take a slot by sorting above a direct hit —
        # which the penalty forbids by construction. On the synthetic corpus that
        # produced a 0.00pp lift while expansion was in fact recovering 60% of the
        # misses. The cut is a ranking decision and must see both candidate sets.
        candidates = dict(fused)
        for fact_id, hit in expanded.items():
            candidates.setdefault(fact_id, hit)
        ordered = self._prune(candidates, project_id=project_id, now=now, limit=limit,
                              include_superseded=include_superseded)
        ordered = self._renumber(ordered)

        degraded = ()
        if self.indexer is None or self.indexer.embedder is None:
            degraded = ("vector",)
        tombstones = self._tombstone_notices(fused, project_id=project_id, limit=5)
        contradictions = self._contradictions(ordered, limit=CONTRADICTION_NOTICES)
        elapsed = (time.perf_counter() - started) * 1000.0
        return RetrievalResult(
            query=query,
            hits=ordered,
            elapsed_ms=elapsed,
            path_sizes=path_sizes,
            degraded=degraded,
            tombstones=tombstones,
            contradictions=contradictions,
            view_id=views.served.view_id if views.served else None,
            view_kind=str(views.served.kind) if views.served else None,
            views_due=views.due,
            view_states=tuple(views.states),
            view_facts=tuple(views.fact_ids),
            view_rebuilt=views.rebuilt,
        )

    # ---------------------------------------------------------- contradictions

    def _contradictions(
        self, hits: Sequence[Hit], *, limit: int
    ) -> tuple[Contradiction, ...]:
        """Unresolved disagreements touching the answer, in a stable order.

        Read *after* pruning, so the notice is about facts the caller is actually getting
        rather than about candidates that did not survive the cut. The other side of a
        disagreement is included even when it is not itself retrievable by this query: a
        fact that disagrees with the answer is exactly the fact the reader needs to see,
        and ranking has no way to know that.

        Nothing here sorts by relevance or picks a side. ``contradicts`` edges carry a NULL
        ``resolution`` by construction (see ``FactStore._record_contradictions``), so the
        only honest presentation is both statements, side by side.
        """
        if not hits:
            return ()
        notices: list[Contradiction] = []
        seen: set[str] = set()
        for hit in hits:
            if hit.fact is None:
                continue
            for other_id in self._contradicting(hit.fact_id):
                if other_id in seen:
                    continue
                other = self.store.get(other_id)
                if other is None or other.visibility is Visibility.TOMBSTONED:
                    # A deleted counterpart is reported as a tombstone notice, not as a
                    # statement: showing its text would undo the deletion.
                    continue
                seen.add(other_id)
                notices.append(
                    Contradiction(
                        fact_id=hit.fact_id,
                        other_id=other_id,
                        statement=hit.fact.statement,
                        other_statement=other.statement,
                    )
                )
                if len(notices) >= limit:
                    return tuple(notices)
        return tuple(notices)

    def _contradicting(self, fact_id: str) -> list[str]:
        """Both directions: a contradiction has no orientation."""
        rows = self.store.db.connection.execute(
            "SELECT src_fact, dst_fact FROM edges WHERE etype = 'contradicts'"
            " AND state = 'active' AND (src_fact = ? OR dst_fact = ?)"
            " ORDER BY src_fact, dst_fact",
            (fact_id, fact_id),
        ).fetchall()
        return [
            row["dst_fact"] if row["src_fact"] == fact_id else row["src_fact"] for row in rows
        ]

    # ------------------------------------------------------------------ views

    def _recall_views(
        self,
        query: str,
        *,
        project_id: str | None,
        now: str,
        limit: int,
        rebuild_views: bool,
    ) -> "_ViewRecall":
        """L4 as a recall path: a view's evidence facts, when the query names its subject.

        Matching asks the query to contain *every* token of the view's subject, and only
        the subject. Two earlier rules failed in opposite directions:

        * "one shared token" claimed 426 views across 34 queries, because with CJK bigrams
          every subject containing 插 shares a token with 插件, and then served whichever
          sorted first. It also let a query for the bare subject 插件 claim a view about
          插件回归, which is a different topic;
        * "every token of subject *and* predicate" was so strict that views became
          unreachable. The predicate is a generic relation (状态, 上线), and no real question
          spells it out — "结算回归有什么经验" never says 状态.

        The subject and nothing else is the line between the two: the subject is what a
        question names, and the predicate is what a question leaves implicit.

        The claim skeleton is not used for matching at all: its remaining words are template
        filler that no question contains. Views are ranked by how specific the matched
        subject is, then by id, so the order cannot depend on row order.
        """
        recall = _ViewRecall()
        tokens = set(query_tokens(query))
        if not tokens:
            return recall

        scored: list[tuple[int, str, object]] = []
        for kind in (ViewKind.LESSON, ViewKind.PLAYBOOK):
            for view in views_of_kind(self.store, kind, project_id=project_id):
                subject = _subject_tokens(view)
                if subject and subject <= tokens:
                    scored.append((-len(subject), view.view_id, view))
        if not scored:
            return recall

        scored.sort(key=lambda item: (item[0], item[1]))
        recall.due = len(scored)
        inducers = _inducers() if rebuild_views else None

        for _, _, view in scored:
            verdict = check(
                self.store, view, now=now, inducers=inducers, verify=rebuild_views
            )
            recall.states.append(str(verdict.state))
            if verdict.usable:
                recall.served = view
                recall.fact_ids.extend(view.evidence_facts)
                break
            if rebuild_views:
                refreshed = rebuild(self.store, view, inducers=_inducers(), now=now)
                if refreshed is not None:
                    recall.rebuilt = True
                    recall.served = refreshed
                    recall.fact_ids.extend(refreshed.evidence_facts)
                    break

        recall.fact_ids = list(dict.fromkeys(recall.fact_ids))[:limit]
        return recall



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
``1 - L2^2 / 2`` for unit vectors, so 0.2 corresponds to a fairly wide cone —
anything above it is a genuine vector-space neighbour, anything below is a KNN
artefact that would otherwise be returned simply for existing.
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
        cross_project: bool = False,
        node_budget: int = NODE_BUDGET,
    ) -> dict[str, Hit]:
        """One hop along whitelisted edges from the top seeds.

        Seed order is score order, so the budget goes to the best anchors.

        Both edge directions are walked, and that is not a convenience: ``same_entity``
        is an undirected relation stored once per unordered pair, so traversing only
        ``src -> dst`` makes a link usable from one endpoint and silently useless from
        the other. Half the graph would be unreachable depending on which fact happened
        to sort first, and the P1 measurement would report "expansion does nothing"
        while the edges were in fact correct.
        """
        seed_ids = list(seeds)[:limit]
        if not seed_ids:
            return {}
        # §8: ``maps_to`` is the one cross-project edge type and it is walked only when the
        # caller authorises it. The fence below still applies unless the caller also asked
        # for no fence, so authorising cross-project *edges* is not the same as authorising
        # cross-project *results* — two separate decisions, and both have to be made.
        edge_types = EXPANDABLE_EDGES + (CROSS_PROJECT_EDGES if cross_project else ())
        placeholders = ",".join("?" for _ in seed_ids)
        types = ",".join("?" for _ in edge_types)
        # The fence is checked on the *neighbour* fact's project, not on the edge's. An
        # edge records the project it was created in, which is the source's; a
        # cross-project edge therefore passes an edge-level filter and leaks the
        # foreign fact into a fenced query.
        sql = (
            "SELECT e.src_fact, e.dst_fact, e.etype,"
            "       s.id AS src_id, s.project_id AS src_project,"
            "       s.lifecycle AS src_lifecycle, s.validity AS src_validity,"
            "       s.visibility AS src_visibility,"
            "       d.id AS dst_id, d.project_id AS dst_project,"
            "       d.lifecycle AS dst_lifecycle, d.validity AS dst_validity,"
            "       d.visibility AS dst_visibility"
            " FROM edges e"
            " JOIN facts s ON s.id = e.src_fact"
            " JOIN facts d ON d.id = e.dst_fact"
            f" WHERE e.src_fact IN ({placeholders}) AND e.etype IN ({types})"
            " AND e.state = 'active'"
        )
        params: list[object] = [*seed_ids, *edge_types]
        rows = self.db.connection.execute(sql, params).fetchall()

        # Reverse direction: edges whose *destination* is a seed.
        reverse_sql = sql.replace(
            f"WHERE e.src_fact IN ({placeholders})", f"WHERE e.dst_fact IN ({placeholders})"
        )
        rows = list(rows) + list(self.db.connection.execute(reverse_sql, params).fetchall())

        found: dict[str, Hit] = {}
        votes: dict[str, int] = {}
        edge_types: dict[str, set[str]] = {}
        seed_set = set(seed_ids)
        for row in rows:
            for neighbour, own_prefix, other_prefix in (
                (row["dst_id"], "dst", "src"),
                (row["src_id"], "src", "dst"),
            ):
                if neighbour in blocked or neighbour in seed_set:
                    continue
                anchor = row[f"{other_prefix}_id"]
                if anchor not in seeds:
                    continue
                if project_id is not None and row[f"{own_prefix}_project"] != project_id:
                    continue
                if not (
                    row[f"{own_prefix}_lifecycle"] == "active"
                    and row[f"{own_prefix}_validity"] == "valid"
                    and row[f"{own_prefix}_visibility"] == "normal"
                ):
                    continue
                # A neighbour reachable from several matched seeds is stronger evidence
                # than one reachable from a single seed, exactly as RRF rewards a fact
                # found by several recall paths. Counting votes makes that expressible;
                # taking the best seed's score does not.
                votes[neighbour] = votes.get(neighbour, 0) + 1
                edge_types.setdefault(neighbour, set()).add(str(row["etype"]))
                if neighbour not in found:
                    found[neighbour] = Hit(
                        fact_id=neighbour,
                        score=0.0,
                        paths=(),
                        expanded_from=anchor,
                    )

        for neighbour, hit in found.items():
            votes_for_hit = min(votes[neighbour], MAX_EXPANSION_VOTES)
            types = tuple(sorted(edge_types[neighbour]))
            found[neighbour] = Hit(
                fact_id=neighbour,
                # One RRF unit per supporting graph path, capped so a hub cannot
                # manufacture relevance by voting many times.
                score=votes_for_hit / (RRF_K + EXPANSION_RANK),
                paths=tuple(f"edge:{etype}" for etype in types),
                expanded_from=hit.expanded_from,
            )
            if len(found) >= node_budget:
                break
        return found

    @staticmethod
    def _renumber(hits: list[Hit]) -> list[Hit]:
        """Assign 1-based ranks once the final ordering is decided."""
        return [
            Hit(
                fact_id=hit.fact_id,
                score=hit.score,
                paths=hit.paths,
                rank=rank,
                fact=hit.fact,
                expanded_from=hit.expanded_from,
            )
            for rank, hit in enumerate(hits, start=1)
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


@dataclass(slots=True)
class _ViewRecall:
    """What the reflection path found, including the cases where it found nothing.

    ``due`` and ``states`` are carried even when no view is served: an expired view and no
    view at all are different situations, and only the first is a degradation.
    """

    fact_ids: list[str] = field(default_factory=list)
    served: object | None = None
    due: int = 0
    states: list[str] = field(default_factory=list)
    rebuilt: bool = False


def _subject_tokens(view) -> set[str]:
    """The words a question would use to name this view's subject.

    Subject only: the predicate is a generic relation that questions do not spell out, and
    the claim skeleton's remaining words are template filler. Matching on either turned the
    channel into something that never fired on a real question.
    """
    return set(query_tokens(str(view.derivation.get("subject", ""))))


_INDUCERS: dict | None = None


def _inducers() -> dict:
    """The inducer registry, resolved once.

    Imported lazily because ``ams.reflect`` imports ``ams.views`` and building the registry
    pulls in the induction pipeline; the retrieval path only needs it when it has decided
    to verify or rebuild.
    """
    global _INDUCERS
    if _INDUCERS is None:
        from ams.reflect import inducers

        _INDUCERS = inducers()
    return _INDUCERS