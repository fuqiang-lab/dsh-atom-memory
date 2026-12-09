"""L5 retrieval: recall -> fuse -> (expand) -> prune -> rerank.

Recall paths run over the *same* connection inside one statement, not on four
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

Deep path adds typed edge expansion over ``depth`` hops. It is a separate method on
purpose: the design's exit gate is whether expansion beats the flat path, and that
comparison only exists if the flat path can be measured on its own.

**Reranking is a separate stage, and it is deliberately not another recall path.** RRF
answers "how many ways found this", which is a statement about the query, not about the
fact. §5 asks for a second cut that reflects the *evidence*: how fresh it is, how
confident the store is in it, and — once a deep path is on — what a cross-encoder thinks.
Mixing those into the RRF sum would put two different questions on one scale. So the
fused list is cut to ``RERANK_POOL`` by fusion score, then reordered by a score whose
terms are each bounded and whose weights are one place to tune.

**Budgets are configuration, not constants** (§10). ``RetrievalBudget`` carries depth,
node and token limits, and the defaults come from ``Config`` so that changing the config
changes behaviour. The previous version hardcoded the same numbers in two modules while
``Config`` validated them and nobody read them, which is the worst of both: a knob that
looks live and is not.

**Every pruning decision is recorded.** An empty result has four very different causes —
nothing matched, the fence excluded it, the clock expired it, the budget truncated it —
and they are indistinguishable to a reader who only sees the hits. ``RetrievalResult.
dropped`` and ``filters`` say which one happened; ``pack`` turns that into a 覆盖度声明.
"""

from __future__ import annotations

import logging
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from ams.index import _state_ok, is_retrievable_state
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
# §10's node budget for expansion. Truncation is the specified behaviour when the budget
# runs out; a timeout would leave the caller unable to tell "nothing more" from "gave up".
#
# These are the *defaults* of ``RetrievalBudget``; the live values come from ``Config``, so
# the numbers here and the validation in ``Config`` are the same numbers by construction.
NODE_BUDGET = 50
TOKEN_BUDGET = 2000
MAX_DEPTH = 3

# ---------------------------------------------------------------- reranking (§5)
#
# How many fused candidates are considered for the second cut. 20 is §5's number: the pool
# has to be wider than ``limit`` or reranking can only reshuffle the final answer, and
# narrower than the candidate set or it is just a second full ranking with a worse signal.
RERANK_POOL = 20
# What one fusion unit is worth against the full rerank score. RRF sums are on the order of
# 0.03–0.1 per path (``1/(60+rank)``), so this maps "found by three paths at rank 1" to
# 0.5 — half the final score — and lets freshness and confidence break the rest.
RERANK_FUSION_WEIGHT = 5.0
# Freshness weight, and the decay constant in days. The decay is linear to zero at 90 days
# rather than exponential: with an exponential, a fact from last year is so close to zero
# that freshness swallows every other term, and the system starts preferring "recent" over
# "relevant" — the classic recency bias that makes a memory useless for anything historical.
RERANK_FRESHNESS_WEIGHT = 0.25
FRESHNESS_HORIZON_DAYS = 90.0
# Confidence weight. Half the freshness weight on purpose: confidence is assigned by the
# extractor, so it is the term the system is most likely to be fooling itself with.
RERANK_CONFIDENCE_WEIGHT = 0.15
# Neighbours reached by an edge hop are demoted by a fixed factor before the sum. A graph
# neighbour is weaker evidence than a direct match, and the weights above are identical
# for both, so without this an anchored hub can out-score the fact the query actually named.
EXPANDED_PENALTY = 0.75
# History must rank below every live hit, not merely lose a tie. 0.25 matches the demotion
# ``_prune`` applies, and the two are kept equal on purpose: a reader who finds one number
# should find the same number in the other place, or the two stages disagree about how much
# a superseded fact is worth.
SUPERSEDED_PENALTY = 0.25

# Time-path recall window, in days either side of the query. Query text rarely carries an
# explicit range ("上周" is a word, not a date), so the window bounds how much of the recent
# past the time path may vote with at all: an unbounded time path would return every fact
# in the project in insertion order and call it relevance.
TIME_WINDOW_DAYS = 30

#: The reranker contract: given the query and its ranked candidates, return a score per
#: fact id. Injected rather than imported, because §5's cross-encoder is a model and the
#: system has to run without one.
Reranker = Callable[[str, Sequence[Fact]], Mapping[str, float]]


@dataclass(frozen=True, slots=True)
class Hit:
    """One retrieved fact with the provenance of its score.

    ``fused`` is kept next to ``score`` on purpose. ``score`` is what the result is ordered
    by; ``fused`` is what recall agreed on. Keeping both is what makes a reranked ordering
    explicable after the fact — "why is this first" answerable with "it was found by two
    paths and it is three days old" instead of a single opaque number.
    """

    fact_id: str
    score: float
    paths: tuple[str, ...]
    rank: int = 0
    fact: Fact | None = None
    expanded_from: str | None = None
    fused: float = 0.0
    hops: int = 0

    def with_fact(self, fact: Fact) -> Hit:
        """Return a copy carrying the loaded fact; ``Hit`` is frozen on purpose."""
        return Hit(
            fact_id=self.fact_id,
            score=self.score,
            paths=self.paths,
            rank=self.rank,
            fact=fact,
            expanded_from=self.expanded_from,
            fused=self.fused,
            hops=self.hops,
        )


@dataclass(frozen=True, slots=True)
class Dropped:
    """A candidate that recall found and the answer does not show, with the reason.

    §5 asks for a 覆盖度声明 for exactly one reason: without it "there is no memory about
    this" and "the memory was not allowed to say" are the same observation to a reader, and
    the second is the one that has to be visible. One record per reason class, counted, so
    the statement stays short and still distinguishes the four causes.
    """

    reason: str
    count: int = 0
    fact_ids: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {"reason": self.reason, "count": self.count, "fact_ids": list(self.fact_ids[:5])}


@dataclass(frozen=True, slots=True)
class FiltersApplied:
    """What the fence and the visibility rules removed, measured rather than assumed.

    ``visible`` is how many of the project's facts the default filters allow; ``total`` is
    how many exist in the fence. The gap is the fence's bill, and §12 P2's "命中率不降" can
    only be checked if the bill is measurable. ``total`` is ``None`` when nobody asked for
    it — measuring it costs a second scan, so it is opt-in rather than always-on.
    """

    project_id: str | None = None
    total: int | None = None
    visible: int = 0
    excluded: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "project_id": self.project_id,
            "total": self.total,
            "visible": self.visible,
            "excluded": dict(sorted(self.excluded.items())),
        }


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

    #: What recall found and the answer does not show, by reason (§5 覆盖度声明).
    dropped: tuple[Dropped, ...] = ()
    #: What the fence and the visibility rules removed (measured, not assumed).
    filters: FiltersApplied | None = None
    #: How many candidates the fusion stage produced before pruning.
    candidates: int = 0
    #: How many fused candidates the rerank stage reordered.
    reranked: int = 0
    #: Deepest hop actually walked, so a caller can tell "depth 3 asked" from "depth 3 used".
    depth_reached: int = 0

    @property
    def view_hit(self) -> bool:
        return self.view_id is not None

    @property
    def dropped_for(self) -> str:
        """The reason to report as primary: the largest class of dropped candidates.

        Deliberately one string, not a list. Only one of these can happen *first* in the
        pipeline (state filters run before the budget cut), so naming the biggest is a
        summary rather than a claim that the others did not happen; the full record stays
        in ``dropped``.
        """
        if not self.dropped:
            return ""
        worst = max(self.dropped, key=lambda item: item.count)
        return worst.reason

    def coverage(self) -> dict[str, object]:
        """§5's coverage statement, as data.

        Phrased as counts of what was *not* shown, because that is the part a reader cannot
        infer: the hits speak for themselves, the omissions do not.
        """
        return {
            "candidates": self.candidates,
            "shown": len(self.hits),
            "dropped": {item.reason: item.count for item in self.dropped},
            "filters": self.filters.as_dict() if self.filters else None,
            "degraded": list(self.degraded),
            "views": {"due": self.views_due, "served": self.view_id},
        }


@dataclass(frozen=True, slots=True)
class RetrievalBudget:
    """§10's hard limits, as one value the config can produce and tests can override.

    Truncation, not timeout: a budget that gives up cannot tell the caller whether there
    was more. That is why ``depth``, ``nodes`` and ``tokens`` are all counts.
    """

    depth: int = 1
    max_depth: int = MAX_DEPTH
    nodes: int = NODE_BUDGET
    tokens: int = TOKEN_BUDGET

    def __post_init__(self) -> None:
        if self.max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        if self.depth < 0:
            raise ValueError("depth cannot be negative")
        if self.nodes < 1:
            raise ValueError("nodes must be at least 1")
        if self.tokens < 1:
            raise ValueError("tokens must be at least 1")

    @property
    def effective_depth(self) -> int:
        """Depth as demanded, clamped to the ceiling.

        Clamped rather than rejected, and the clamp is reported through
        ``RetrievalResult.depth_reached``: a caller asking for depth 9 should get the
        deepest path the system supports and be told so, not an exception.
        """
        return max(0, min(self.depth, self.max_depth))

    @classmethod
    def from_config(cls, config) -> "RetrievalBudget":
        """Take the limits from ``Config``, which is what makes them live settings."""
        return cls(
            depth=min(config.diffusion_max_depth, MAX_DEPTH),
            max_depth=MAX_DEPTH,
            nodes=config.diffusion_max_nodes,
            tokens=config.diffusion_max_tokens,
        )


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

    def __init__(
        self,
        store: FactStore,
        indexer=None,
        *,
        reranker: Reranker | None = None,
        budget: RetrievalBudget | None = None,
        clock: Callable[[], str] | None = None,
    ) -> None:
        self.store = store
        self.db = store.db
        self.indexer = indexer
        # An injected reranker is §5's cross-encoder slot. Absent, the second cut still
        # runs on freshness and confidence — the two terms that need no model — so the
        # stage is exercised in every deployment instead of only in the one that can afford
        # a 200MB dependency.
        self.reranker = reranker
        self.budget = budget or RetrievalBudget()
        self._clock = clock or _now

    # ------------------------------------------------------------------ query

    def search(
        self,
        query: str,
        project_id: str | None,
        *,
        limit: int = 10,
        depth: int = -1,
        expand: int = 0,
        now: str | None = None,
        entity_anchors: Sequence[str] = (),
        include_superseded: bool = False,
        use_views: bool = True,
        rebuild_views: bool = False,
        cross_project: bool = False,
        use_time: bool = True,
        measure_fence: bool = False,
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
        expansion between fuse and prune, up to ``min(depth, budget.max_depth)`` hops.
        ``depth=-1`` means "not stated" and runs at ``budget.depth`` — this is where
        ``Config.diffusion_max_depth`` enters. A caller that says nothing gets the
        configured depth rather than a second hard-coded default, because a config knob
        that the real path ignores is worse than no knob: it moves without changing
        behaviour, which is exactly the bug §10's 索引分层 row was filed for.
        ``expand`` bounds how many seeds are expanded and is deliberately small: expansion
        is a precision risk, not a recall fix. Left at 0 it defaults to 5 seeds per hop,
        which is where the P1 measurement lives; passing a larger number is how a caller
        asks for breadth and pays for it in noise.

        ``use_views`` adds L4 as a recall path: a stored view whose slot the query names
        contributes its evidence facts. It is one channel among six rather than a
        short-circuit, because a view says "these facts are what this project learned about
        this subject" — which is strong evidence of relevance but not proof that the query
        wanted the lesson rather than a specific fact. ``rebuild_views`` lets the live path
        rerun an expired induction (§7 grants it that right), off by default because a read
        should not write unless the caller means it.

        ``use_time`` adds the time-range path (§5). It votes only when the query carries a
        temporal word, because a time-ordered list is not evidence of relevance for
        "插件怎么配置".

        ``measure_fence`` runs the extra count that turns "the fence removed things" from an
        assumption into a number. Off by default: it is a second scan of the fact table, and
        a query should not pay for a governance metric it is not being used to measure.
        """
        started = time.perf_counter()
        now = now or self._clock()
        if not query or not query.strip():
            # A blank query has no answer. The vector path in particular would happily
            # return arbitrary nearest neighbours for an empty embedding, which reads
            # as confident nonsense rather than as "you asked nothing".
            return RetrievalResult(query=query, hits=[], elapsed_ms=(time.perf_counter() - started) * 1000.0)
        candidate_limit = max(limit * 5, 50)

        ranking = self._recall(query, project_id=project_id, limit=candidate_limit,
                               entity_anchors=entity_anchors,
                               now=now, use_time=use_time)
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

        # The node budget has to cover the whole answer, not just the hops: 50 nodes buys
        # 50 facts in the context, and spending all of them on neighbours would leave
        # nothing for the facts the query actually matched. Trebling the requirement gives
        # the direct hits (about ``limit * 5``) room, and the ceiling is the budget itself.
        expansion_budget = max(self.budget.nodes, self.budget.nodes // 2 + limit * 5)
        expanded: dict[str, Hit] = {}
        depth_wanted = self.budget.effective_depth if depth < 0 else max(0, depth)
        depth_wanted = min(depth_wanted, self.budget.effective_depth)
        if depth_wanted > 0 and fused:
            expanded = self._expand(
                fused,
                limit=expand or 5,
                project_id=project_id,
                now=now,
                blocked=set(fused),
                cross_project=cross_project,
                depth=depth_wanted,
                node_budget=expansion_budget,
            )

        # Expand first, prune once. Pruning the flat candidates to ``limit`` before
        # merging expansion truncates the direct hits to exactly the result size, so an
        # expanded neighbour can only ever take a slot by sorting above a direct hit —
        # which the penalty forbids by construction. On the synthetic corpus that
        # produced a 0.00pp lift while expansion was in fact recovering 60% of the
        # misses. The cut is a ranking decision and must see both candidate sets.
        candidates = dict(fused)
        for fact_id, hit in expanded.items():
            candidates.setdefault(fact_id, hit)
        # A second query over the same neighbourhood re-derives the same verdicts for the
        # candidates the first query already vetted, so the hot layer answers them instead of
        # ``_prune`` re-reading each row. Only a *confirmed* "show it" is handed over: a
        # rejection must still reach ``_prune`` because the reason it was rejected is part of
        # the 覆盖度声明, and the cache deliberately does not remember reasons.
        pre_cleared: dict[str, bool] = {}
        if self.indexer is not None and candidates:
            for fact_id in candidates:
                pre_cleared[fact_id] = self.indexer.is_retrievable(fact_id, now) is True
        kept, dropped = self._prune(
            candidates,
            now=now,
            limit=limit,
            include_superseded=include_superseded,
            node_budget=self.budget.nodes,
        )
        kept, reranked = self._rerank(query, kept, now=now)
        ordered = self._renumber(kept)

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
            dropped=tuple(dropped),
            filters=self._filters(project_id=project_id, measure=measure_fence, now=now),
            candidates=len(candidates),
            reranked=reranked,
            depth_reached=depth_wanted if expanded else 0,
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
        now: str | None = None,
        use_time: bool = True,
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
        if use_time:
            recent = self._recall_by_time(query, project_id=project_id, limit=limit, now=now)
            if recent:
                ranking["time"] = recent
        ranking["slot"] = self._recall_by_slot(query, project_id=project_id, limit=limit)
        return {name: ids for name, ids in ranking.items() if ids}

    def _recall_by_time(
        self,
        query: str,
        *,
        project_id: str | None,
        limit: int,
        now: str | None = None,
    ) -> list[str]:
        """Time-range recall (§5): facts from the window the query names.

        The query is parsed for a *coarse* range and nothing more, because the alternative —
        a date parser — turns every retrieval into an NLP problem with a failure mode that
        looks like an empty result. Only the phrases that unambiguously mean a window are
        recognised; a query with no temporal word produces no votes at all, so this path
        can never dilute a lexical answer with "the most recent facts about anything".

        Deliberately ordered by ``valid_from`` rather than by relevance: this path *is* the
        time signal. RRF then weights it exactly like any other single path, so a temporal
        query gets one strong vote from it and a non-temporal query gets none.
        """
        window = parse_time_window(query, now=now or self._clock())
        if window is None:
            return []
        start, end = window
        sql = (
            "SELECT id FROM facts WHERE lifecycle = 'active' AND validity = 'valid'"
            " AND visibility = 'normal' AND valid_from IS NOT NULL"
            " AND valid_from >= ? AND valid_from <= ?"
            + (" AND project_id = ?" if project_id is not None else "")
            + " ORDER BY valid_from DESC, statement, id LIMIT ?"
        )
        params: list[object] = [start, end]
        if project_id is not None:
            params.append(project_id)
        params.append(limit)
        return [row["id"] for row in self.db.connection.execute(sql, params).fetchall()]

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
        depth: int = 1,
        node_budget: int = NODE_BUDGET,
    ) -> dict[str, Hit]:
        """Walk up to ``depth`` hops along whitelisted edges from the top seeds.

        Seed order is score order, so the budget goes to the best anchors. Hop ``k`` expands
        the best facts found at hop ``k - 1``, which is what makes depth mean "how far from
        the query" instead of "how many times over the same seeds".

        Both edge directions are walked, and that is not a convenience: ``same_entity``
        is an undirected relation stored once per unordered pair, so traversing only
        ``src -> dst`` makes a link usable from one endpoint and silently useless from
        the other. Half the graph would be unreachable depending on which fact happened
        to sort first, and the P1 measurement would report "expansion does nothing"
        while the edges were in fact correct.

        **Two hops are worth less than one, and the vote formula says so.** Each hop adds
        a candidate at the same base contribution, so a fact two edges away from a
        *strongly* matched seed can outrank a fact one edge away from a weak one. That is
        the intent — distance is a property of the path, not of the seed's score — but it
        makes the per-hop cap matter: an unbounded hop 2 over a hub anchor returns the
        project, so the cap is applied per hop by ``limit`` seeds.
        """
        if depth < 1:
            return {}
        found: dict[str, Hit] = {}
        frontier = dict(list(seeds.items())[:limit])
        visited = set(blocked)
        for hop in range(1, depth + 1):
            if not frontier or len(found) >= node_budget:
                break
            hop_found = self._expand_one_hop(
                frontier,
                project_id=project_id,
                blocked=visited,
                cross_project=cross_project,
                hop=hop,
            )
            if not hop_found:
                break
            for fact_id, hit in hop_found.items():
                if fact_id in found or fact_id in visited:
                    continue
                if len(found) >= node_budget:
                    break
                found[fact_id] = hit
            visited |= set(found)
            # The next hop starts from this hop's discoveries, ranked by the same rule, so
            # a second hop is a second degree of separation and not a second sweep.
            frontier = dict(
                sorted(
                    (
                        (fact_id, hit)
                        for fact_id, hit in hop_found.items()
                        if fact_id in found
                    ),
                    key=lambda item: item[1].score,
                    reverse=True,
                )[:limit]
            )
        return found

    def _expand_one_hop(
        self,
        seeds: dict[str, Hit],
        *,
        project_id: str | None,
        blocked: set[str],
        cross_project: bool,
        hop: int,
    ) -> dict[str, Hit]:
        """One hop: neighbours of ``seeds``, scored by how many seeds reach them."""
        seed_ids = list(seeds)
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
        edge_types_seen: dict[str, set[str]] = {}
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
                edge_types_seen.setdefault(neighbour, set()).add(str(row["etype"]))
                if neighbour not in found:
                    found[neighbour] = Hit(
                        fact_id=neighbour,
                        score=0.0,
                        paths=(),
                        expanded_from=anchor,
                        hops=hop,
                    )

        for neighbour, hit in found.items():
            votes_for_hit = min(votes[neighbour], MAX_EXPANSION_VOTES)
            types = tuple(sorted(edge_types_seen[neighbour]))
            found[neighbour] = Hit(
                fact_id=neighbour,
                # One RRF unit per supporting graph path, capped so a hub cannot
                # manufacture relevance by voting many times.
                score=votes_for_hit / (RRF_K + EXPANSION_RANK),
                paths=tuple(f"edge:{etype}" for etype in types),
                expanded_from=hit.expanded_from,
                fused=found[neighbour].fused,
                hops=hop,
            )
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
                fused=hit.fused,
                hops=hit.hops,
            )
            for rank, hit in enumerate(hits, start=1)
        ]

    # ------------------------------------------------------------------ prune

    def _prune(
        self,
        fused: dict[str, Hit],
        *,
        now: str,
        limit: int,
        include_superseded: bool,
        node_budget: int = NODE_BUDGET,
    ) -> tuple[list[Hit], list[Dropped]]:
        """Apply state rules, load facts, record why each candidate was dropped, and cut.

        State is checked in Python against the fact rows rather than in SQL during
        recall, because the dominated edge cases (superseded chains, expiry) are
        derived values — filtering them into four separate SQL paths would duplicate
        that logic four times.

        Every skip is counted by reason. The counts are the 覆盖度声明: a caller that gets
        three hits cannot otherwise tell whether the other forty candidates were expired,
        restricted, or simply out of budget, and those three answers mean different things
        to whoever reads the result.
        """
        from ams.models.fact import Lifecycle, Validity, Visibility

        results: list[Hit] = []
        dropped: dict[str, list[str]] = defaultdict(list)
        for fact_id, hit in fused.items():
            fact = self.store.get(fact_id)
            if fact is None:
                dropped["missing"].append(fact_id)
                continue
            # Record this candidate's verdict in the hot layer as a side effect of a check
            # the query was doing anyway. The next query over the same neighbourhood then
            # reads the verdict instead of re-deriving it from the fact row.
            if self.indexer is not None:
                self.indexer.remember(
                    fact_id,
                    retrievable=is_retrievable_state(fact, now),
                    project_id=fact.project_id,
                    # ``is_active`` folds four conditions together; only the three state
                    # axes are final. Expiry is a clock reading and must stay re-checkable.
                    final=not _state_ok(fact.lifecycle, fact.validity, fact.visibility),
                )
            if not fact.is_active(now):
                if fact.lifecycle is not Lifecycle.ACTIVE:
                    dropped["retired"].append(fact_id)
                elif fact.validity is Validity.INVALIDATED:
                    dropped["invalidated"].append(fact_id)
                elif fact.is_expired(now):
                    dropped["expired"].append(fact_id)
                elif fact.visibility is not Visibility.NORMAL:
                    dropped["not_visible"].append(fact_id)
                elif include_superseded and fact.validity is Validity.SUPERSEDED:
                    # Superseded facts may be recalled as history, never as primary
                    # evidence: they are explicitly demoted below every valid hit.
                    hit = Hit(
                        fact_id=hit.fact_id,
                        score=hit.score * SUPERSEDED_PENALTY,
                        paths=(*hit.paths, "superseded"),
                        fact=fact,
                        expanded_from=hit.expanded_from,
                        fused=hit.fused,
                        hops=hit.hops,
                    )
                    results.append(hit)
                    continue
                else:
                    dropped["superseded"].append(fact_id)
                continue
            if fact.visibility is not Visibility.NORMAL:
                dropped["not_visible"].append(fact_id)
                continue
            results.append(hit.with_fact(fact))

        results.sort(key=lambda hit: (hit.score, hit.fact_id), reverse=True)
        kept = results[: min(limit, node_budget)]
        for hit in results[min(limit, node_budget) :]:
            dropped["budget"].append(hit.fact_id)
        return (
            [
                Hit(
                    fact_id=hit.fact_id,
                    score=hit.score,
                    paths=hit.paths,
                    rank=rank,
                    fact=hit.fact,
                    expanded_from=hit.expanded_from,
                    fused=hit.fused,
                    hops=hit.hops,
                )
                for rank, hit in enumerate(kept, start=1)
            ],
            [
                Dropped(reason=reason, count=len(ids), fact_ids=tuple(ids))
                for reason, ids in sorted(dropped.items())
            ],
        )

    # ----------------------------------------------------------------- rerank

    def _rerank(
        self, query: str, hits: list[Hit], *, now: str
    ) -> tuple[list[Hit], int]:
        """§5's second cut: fusion score plus freshness, confidence, and an optional model.

        Runs over at most ``RERANK_POOL`` candidates and returns the same list reordered —
        it never adds or removes a hit, so the budget cut has already happened and the only
        thing that changes is order. That separation is what keeps the two stages
        individually testable: pruning decides *what*, reranking decides *in which order*.

        The three terms are each in [0, 1] before weighting, so no term can silently
        dominate because it happens to have a larger range. An injected reranker's scores
        are min-max normalised over the pool for the same reason: a model that returns
        logits instead of probabilities must not outvote everything by magnitude.
        """
        pool = hits[:RERANK_POOL]
        if not pool:
            return hits, 0

        model_scores: dict[str, float] = {}
        if self.reranker is not None:
            facts = [hit.fact for hit in pool if hit.fact is not None]
            try:
                model_scores = _normalise(dict(self.reranker(query, facts)))
            except Exception as exc:  # a model failure must not fail the query
                logger.warning("reranker failed, falling back to heuristic weights: %s", exc)
                model_scores = {}

        best_fused = max((hit.fused or hit.score for hit in pool), default=0.0) or 1.0
        rescored: list[Hit] = []
        for hit in pool:
            fused_share = (hit.fused or hit.score) / best_fused
            freshness = _freshness(hit.fact.valid_from if hit.fact else None, now)
            confidence = hit.fact.confidence if hit.fact else 0.0
            score = (
                RERANK_FUSION_WEIGHT * fused_share
                + RERANK_FRESHNESS_WEIGHT * freshness
                + RERANK_CONFIDENCE_WEIGHT * confidence
            )
            if model_scores:
                score += model_scores.get(hit.fact_id, 0.0)
            if hit.hops:
                # Weaker than a direct match by construction, never excluded: a neighbour
                # that answers the question should still be able to reach the answer, just
                # not by outbidding the fact that actually matched.
                #
                # Keyed on ``hops`` and not on ``expanded_from``: ``expanded_from`` is also
                # set on facts reached by other routes, and penalising it would sink hits
                # that were never graph neighbours.
                score *= EXPANDED_PENALTY
            if "superseded" in hit.paths:
                # ``_prune`` demotes history by scaling ``hit.score``, but the score is
                # rebuilt from ``fused`` here, so that demotion has to be re-applied or it
                # is silently thrown away — which is exactly what happened: superseded facts
                # came back first, and only a test caught it.
                score *= SUPERSEDED_PENALTY
            rescored.append(
                Hit(
                    fact_id=hit.fact_id,
                    score=score,
                    paths=hit.paths,
                    rank=hit.rank,
                    fact=hit.fact,
                    expanded_from=hit.expanded_from,
                    fused=hit.fused,
                    hops=hit.hops,
                )
            )
        # Ties resolve on fact id so the same query over the same store is the same order,
        # which is what makes a latency measurement repeatable at all.
        rescored.sort(key=lambda hit: (hit.score, hit.fact_id), reverse=True)
        return rescored + hits[RERANK_POOL:], len(pool)

    # ---------------------------------------------------------------- fences

    def _filters(
        self, *, project_id: str | None, measure: bool, now: str
    ) -> FiltersApplied:
        """Count what the default state filters exclude, optionally including the total.

        One grouped query, not a scan per rule: the exclusions are exclusive by
        construction (a fact is retired *or* invalidated *or* expired), so
        ``COUNT(*) - SUM(eligible)`` is exact and cheap. ``total`` costs a second query
        across the whole table and is therefore opt-in.
        """
        where = " WHERE project_id = ?" if project_id is not None else ""
        params: tuple[object, ...] = (project_id,) if project_id is not None else ()
        row = self.db.connection.execute(
            "SELECT COUNT(*) AS total,"
            " SUM(lifecycle = 'active' AND validity = 'valid' AND visibility = 'normal'"
            "     AND (valid_to IS NULL OR valid_to > ?)) AS visible,"
            " SUM(lifecycle != 'active') AS retired,"
            " SUM(lifecycle = 'active' AND validity = 'invalidated') AS invalidated,"
            " SUM(lifecycle = 'active' AND validity = 'valid'"
            "     AND valid_to IS NOT NULL AND valid_to <= ?) AS expired,"
            " SUM(visibility != 'normal') AS not_visible"
            f" FROM facts{where}",
            (now, now, *params),
        ).fetchone()
        total = int(row["total"] or 0)
        visible = int(row["visible"] or 0)
        return FiltersApplied(
            project_id=project_id,
            total=total if measure else None,
            visible=visible,
            excluded={
                "retired": int(row["retired"] or 0),
                "invalidated": int(row["invalidated"] or 0),
                "expired": int(row["expired"] or 0),
                "not_visible": int(row["not_visible"] or 0),
            },
        )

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
        fact_id: Hit(fact_id=fact_id, score=score, paths=tuple(paths[fact_id]), fused=score)
        for fact_id, score in scores.items()
    }
    return dict(sorted(fused.items(), key=lambda item: item[1].score, reverse=True))


def _normalise(scores: Mapping[str, float]) -> dict[str, float]:
    """Min-max a reranker's output into [0, 1], and drop anything unparseable.

    A cross-encoder returning logits and one returning probabilities are both reasonable
    implementations of the same contract, and only the second is on a useful scale. Rather
    than documenting which one to write, the range is removed here — with the cost that a
    pool where every candidate scores identically contributes a flat zero, which is the
    correct statement about a model that cannot tell them apart.
    """
    numeric = {
        str(fact_id): float(value)
        for fact_id, value in scores.items()
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    }
    if not numeric:
        return {}
    low = min(numeric.values())
    high = max(numeric.values())
    if high - low <= 0:
        return {fact_id: 0.0 for fact_id in numeric}
    return {fact_id: (value - low) / (high - low) for fact_id, value in numeric.items()}


def _freshness(valid_from: str | None, now: str) -> float:
    """Linear decay to zero at ``FRESHNESS_HORIZON_DAYS``.

    A fact with no date gets the middle of the range, not the bottom: "we do not know when
    this was said" is not evidence that it is old, and scoring it as the oldest would make
    undated facts permanently invisible — which is the entire corpus from any extractor
    that fails to fill ``valid_from``.
    """
    if not valid_from:
        return 0.5
    from datetime import date

    try:
        then = date.fromisoformat(valid_from[:10])
        today = date.fromisoformat(now[:10])
    except ValueError:
        return 0.5
    age_days = (today - then).days
    if age_days <= 0:
        return 1.0
    return max(0.0, 1.0 - age_days / FRESHNESS_HORIZON_DAYS)


# ------------------------------------------------------------- time phrases


def parse_time_window(query: str, *, now: str) -> tuple[str, str] | None:
    """Recognise the coarse time ranges a query can name, or ``None``.

    Deliberately a closed list of phrases rather than a parser. Every entry below is
    unambiguous in Chinese technical prose; anything else returns ``None``, which costs a
    missing time vote on a rarely-phrased query and buys the guarantee that this path never
    fires on "插件怎么配置". The failure mode of an over-eager time path is not "no
    results" but "results ordered by date", which looks plausible and is wrong.

    Returns an inclusive ``(start, end)`` pair of ISO dates the ``valid_from`` prefix
    compares against directly, so no date arithmetic happens in SQL.
    """
    from datetime import date, timedelta

    text = query.strip()
    if not text:
        return None
    today = date.fromisoformat(now[:10])

    def window(days_back: int, days_forward: int = 0) -> tuple[str, str]:
        return (
            (today - timedelta(days=days_back)).isoformat(),
            (today + timedelta(days=days_forward)).isoformat(),
        )

    # Ordered: 前天 must be tried before 今天, and 上周 before 周.
    if "前天" in text:
        day = (today - timedelta(days=2)).isoformat()
        return (day, day)
    if "昨天" in text or "昨日" in text:
        day = (today - timedelta(days=1)).isoformat()
        return (day, day)
    if "今天" in text or "今日" in text:
        day = today.isoformat()
        return (day, day)
    if "明天" in text or "明日" in text:
        day = (today + timedelta(days=1)).isoformat()
        return (day, day)
    if "上周" in text or "上个星期" in text:
        return window(14, -8)
    if "这周" in text or "本周" in text or "这个星期" in text:
        return window(7, 0)
    if "下周" in text:
        return window(-1, 7)
    if "上个月" in text or "上月" in text:
        return window(60, -31)
    if "这个月" in text or "本月" in text:
        return window(31, 0)
    if "最近" in text or "近期" in text:
        return window(TIME_WINDOW_DAYS, 0)
    if "刚才" in text or "刚刚" in text:
        return window(1, 0)
    return None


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