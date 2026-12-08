"""L2 edge generation.

The design specifies an edge whitelist and the constraints around it, but not how
edges come to exist. That gap is where graph features usually fail: an edge generator
that infers too much turns the graph into a second, unauditable source of truth, and
one that infers too little makes expansion pointless.

Three rules keep it honest:

1. **Every edge cites evidence.** ``evidence_ref`` is mandatory and points at a block
   id, the same unit provenance uses. An edge that cannot say where it came from is
   indistinguishable from a guess, and P1's noise measurement would have no way to
   attribute a bad expansion.
2. **Only structural relations are inferred, never semantic ones.** ``same_entity``,
   ``before`` and ``supersedes`` are decidable from slots and timestamps. ``supports``
   and ``refines`` need judgement, so they are *not* generated here — an LLM may
   propose them through the side-LLM path, and they land as low-confidence proposals.
   Generating them from heuristics would inflate the graph with relations nobody can
   verify, and P1 would then measure the heuristic instead of the feature.
3. **No cross-project edges.** ``maps_to`` is the only cross-project type and it
   requires explicit authorisation, so it is never produced automatically.

``same_entity`` is deliberately scoped to the same project and the same day-window
bounded by ``ENTITY_LINK_WINDOW_DAYS``. Unbounded entity linking on a personal corpus
connects everything to everything (a person says "调度器" in every session), which makes
1-hop expansion return the entire project and look like high recall while being noise.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable, Sequence

from ams.models.fact import Fact, Lifecycle, Validity, Visibility
from ams.store import FactStore, record_edge

logger = logging.getLogger(__name__)

# How far apart two facts sharing an entity anchor may be while still being linked.
ENTITY_LINK_WINDOW_DAYS = 7
# Below this many shared anchors the link is a coincidence, not a relation.
#
# Kept at 1. Raising it is the most effective density knob (bench/p1/sweep.py: overlap 2
# drops mean degree from 7.1 to 1.17), but on the only corpus available that knob is
# degenerate: every fact there carries exactly two anchors and they are precisely its
# (subject, object) pair, so "two shared anchors" means "identical slot", which is the
# dedup key. Such an edge connects two facts that are already known to be the same one.
# The low degree is a property of the corpus, not of the rule. Raising this must wait
# for a corpus where anchors are independent of the slots.
ENTITY_LINK_MIN_OVERLAP = 1
# How many facts one anchor may link before the anchor stops being informative.
#
# This cap is the difference between a useful graph and a hairball. An anchor used by
# 200 facts ("插件", "数据库") links all of them, so 1-hop expansion from any hit
# returns the entire project: expansion then adds no information, only latency, and a
# measurement of "does expansion help" returns zero for the wrong reason. Ranking by
# anchor specificity — link only the strongest neighbours of a hub — keeps edges
# proportional to facts rather than quadratic in them.
ENTITY_HUB_CAP = 12
# Neighbours a hub anchor links *to each fact*, not neighbours per anchor.
#
# ``hub_cap`` alone bounds the group size but each pair in that group still produces an
# edge, so a group of 12 makes up to 66 edges per anchor. This is the pairwise cap that
# actually bounds degree: each fact keeps at most this many of its closest
# co-anchored facts per anchor.
ENTITY_PAIRWISE_CAP = 3
# Only facts that are actually retrievable participate: linking a retired or
# tombstoned fact would create edges that can never be traversed, i.e. dangling edges
# by construction.
LINKABLE = (
    Lifecycle.ACTIVE,
    Validity.VALID,
    Visibility.NORMAL,
)

GENERATED_TYPES = ("same_entity", "before", "supersedes")


@dataclass(frozen=True, slots=True)
class EdgeProposal:
    """One edge the generator believes in, with the evidence that justifies it."""

    src_fact: str
    dst_fact: str
    etype: str
    confidence: float
    evidence_ref: str

    @property
    def identity(self) -> tuple[str, str, str]:
        return (self.src_fact, self.dst_fact, self.etype)


@dataclass
class GenerationReport:
    proposed: int = 0
    written: int = 0
    skipped_duplicate: int = 0
    by_type: dict[str, int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.by_type is None:
            self.by_type = {}

    def to_dict(self) -> dict[str, object]:
        return {
            "proposed": self.proposed,
            "written": self.written,
            "skipped_duplicate": self.skipped_duplicate,
            "by_type": dict(sorted(self.by_type.items())),
        }


def _day(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _fact_order(fact: Fact) -> tuple[str, str, str, str]:
    """Content-based identity order, used wherever the generator needs a tiebreak.

    Sorting on ``fact_id`` looked deterministic and was not: ids are uuid4, so they order
    differently in every database. Every tiebreak therefore has to be made of content —
    when it is, the same corpus yields the same graph from any insertion order, which is
    what makes a full rebuild a *reproduction* of the graph rather than a new one.
    """
    block = fact.sources[0].block_id if fact.sources else ""
    return (fact.valid_from or "", fact.statement, block, fact.fact_id)


def _evidence(fact: Fact) -> str:
    """The block id an edge cites.

    A fact's evidence is its first source block. Edges are derived from the facts, so
    citing the fact's own provenance keeps the whole chain traceable to the source file.
    """
    if not fact.sources:
        return ""
    return fact.sources[0].block_id


@dataclass(frozen=True, slots=True)
class _Candidate:
    """One admissible ``same_entity`` pair and the strength of the reading that found it."""

    left: Fact
    right: Fact
    overlap: int


def _candidate_order(candidate: _Candidate) -> tuple:
    """Total order over candidates, so the per-fact cap admits the same pairs every run.

    Strongest reading first (more shared anchors), then nearest in time, then by content
    to break the remaining ties. Without the content tiebreak the sort is still ambiguous
    for the symmetric case, and an ambiguous sort is what makes a cap non-reproducible.
    """
    left_day, right_day = _day(candidate.left.valid_from), _day(candidate.right.valid_from)
    gap = abs((left_day - right_day).days) if left_day and right_day else 10**6
    return (-candidate.overlap, gap, _fact_order(candidate.left), _fact_order(candidate.right))


class EdgeGenerator:
    """Derives structural edges from the fact table."""

    def __init__(
        self,
        store: FactStore,
        *,
        entity_window_days: int = ENTITY_LINK_WINDOW_DAYS,
        min_overlap: int = ENTITY_LINK_MIN_OVERLAP,
        hub_cap: int = ENTITY_HUB_CAP,
        pairwise_cap: int = ENTITY_PAIRWISE_CAP,
    ) -> None:
        self.store = store
        self.db = store.db
        self.entity_window_days = entity_window_days
        self.min_overlap = min_overlap
        self.hub_cap = hub_cap
        self.pairwise_cap = pairwise_cap

    # ------------------------------------------------------------------ entry

    def generate(self, facts: Sequence[Fact] | None = None) -> GenerationReport:
        """Propose and persist every structural edge. Idempotent."""
        facts = list(facts) if facts is not None else self._linkable_facts()
        report = GenerationReport()
        proposals = [
            *self.propose_entity_links(facts),
            *self.propose_ordering(facts),
        ]
        report.proposed = len(proposals)
        for proposal in proposals:
            if not proposal.evidence_ref:
                # Rule 1: no evidence, no edge.
                continue
            if self._exists(proposal):
                report.skipped_duplicate += 1
                continue
            record_edge(
                self.store,
                src_fact=proposal.src_fact,
                dst_fact=proposal.dst_fact,
                etype=proposal.etype,
                confidence=proposal.confidence,
                created_by="extractor",
                evidence_ref=proposal.evidence_ref,
            )
            report.written += 1
            report.by_type[proposal.etype] = report.by_type.get(proposal.etype, 0) + 1
        return report

    def _linkable_facts(self) -> list[Fact]:
        rows = self.db.connection.execute(
            "SELECT * FROM facts WHERE lifecycle = 'active' AND validity = 'valid'"
            " AND visibility = 'normal'"
        ).fetchall()
        # Sorted in Python, not by SQL: the tiebreak has to be content (``_fact_order``),
        # and part of that content - the first source block id - lives in another table.
        return sorted((self.store._row_to_fact(row) for row in rows), key=_fact_order)

    def _exists(self, proposal: EdgeProposal) -> bool:
        row = self.db.connection.execute(
            "SELECT 1 FROM edges WHERE src_fact = ? AND dst_fact = ? AND etype = ?"
            " AND state = 'active' LIMIT 1",
            (proposal.src_fact, proposal.dst_fact, proposal.etype),
        ).fetchone()
        return row is not None

    # ----------------------------------------------------------- same_entity

    def propose_entity_links(self, facts: Sequence[Fact]) -> list[EdgeProposal]:
        """Link facts that share an entity anchor within a bounded time window.

        Direction matters. ``same_entity`` is stored as an undirected relation but a
        self-referential edge set doubles every pair, so each unordered pair is emitted
        once, with the earlier fact as ``src``. The retriever treats these as
        traversable in one direction only; that is acceptable because expansion seeds
        are ranked, and a pair link is only useful from the hit towards the miss.

        **Contradicting pairs are excluded.** Two facts that share a subject and
        predicate but disagree on the object are precisely the case where "same entity"
        is true and "same claim" is false. Linking them would let expansion present a
        contradicted fact as corroboration, which is the one thing invariant 5 forbids.
        On the synthetic corpus this rule accounted for 90% of the generator's errors:
        every labelled contradiction shares an anchor by construction.

        **Enumerate, then admit.** Candidates are collected for every anchor first and
        the per-fact cap is applied afterwards to the candidates in a fixed order. Doing
        it in one pass — capping as pairs are discovered — made the output depend on the
        order anchors happened to be visited in, and therefore on the row order the fact
        query returned: two runs over the same table produced 654 and 657 edges. A cap
        that is not order-independent cannot be repaired idempotently, so P3 requires
        this shape.
        """
        conflicts = self._conflicting_pairs()
        by_anchor: dict[str, list[Fact]] = defaultdict(list)
        for fact in facts:
            if not self._is_linkable(fact):
                continue
            for anchor in fact.entity_anchors:
                normalised = anchor.strip().lower()
                if normalised:
                    by_anchor[normalised].append(fact)

        candidates: dict[tuple[str, str], _Candidate] = {}
        for anchor in sorted(by_anchor):
            group = by_anchor[anchor]
            if len(group) < 2:
                continue
            ordered = sorted(group, key=_fact_order)
            # A hub anchor links only its nearest neighbours. See ENTITY_HUB_CAP: an
            # uncapped hub makes the graph complete, and expansion over a complete graph
            # is a full table scan wearing a costume.
            if len(ordered) > self.hub_cap:
                ordered = self._closest(ordered)
            for index, left in enumerate(ordered):
                for right in ordered[index + 1 :]:
                    if left.fact_id == right.fact_id:
                        continue
                    if left.project_id != right.project_id:
                        # Rule 3: never cross a project fence automatically.
                        continue
                    if not self._within_window(left, right):
                        continue
                    if frozenset((left.fact_id, right.fact_id)) in conflicts:
                        # Shared entity, opposite claim. Not an equivalence link; it is
                        # a contradiction, and the store already recorded one.
                        continue
                    overlap = self._anchor_overlap(left, right)
                    if overlap < self.min_overlap:
                        continue
                    previous = candidates.get((left.fact_id, right.fact_id))
                    if previous is None:
                        candidates[(left.fact_id, right.fact_id)] = _Candidate(
                            left, right, overlap
                        )
                    elif overlap > previous.overlap:
                        # Two anchors agree on the same pair: keep the stronger reading
                        # rather than whichever was met first.
                        candidates[(left.fact_id, right.fact_id)] = _Candidate(
                            left, right, overlap
                        )

        proposals: list[EdgeProposal] = []
        # Per fact, across every anchor. The cap is per fact rather than per anchor group,
        # because a fact with several popular anchors would otherwise collect a full quota
        # from each and end up in the hundreds.
        neighbours: dict[str, list[str]] = defaultdict(list)
        for candidate in sorted(candidates.values(), key=_candidate_order):
            left, right = candidate.left, candidate.right
            if len(neighbours[left.fact_id]) >= self.pairwise_cap:
                continue
            if len(neighbours[right.fact_id]) >= self.pairwise_cap:
                continue
            neighbours[left.fact_id].append(right.fact_id)
            neighbours[right.fact_id].append(left.fact_id)
            proposals.append(
                EdgeProposal(
                    src_fact=left.fact_id,
                    dst_fact=right.fact_id,
                    etype="same_entity",
                    # Confidence falls as the gap grows: a link between facts a
                    # week apart is weaker evidence of relatedness than one made
                    # in the same session.
                    confidence=self._entity_confidence(left, right, candidate.overlap),
                    evidence_ref=_evidence(left) or _evidence(right),
                )
            )
        return proposals

    def _conflicting_pairs(self) -> set[frozenset[str]]:
        """Pairs that disagree, so an equivalence link between them would be a lie.

        Two sources, deliberately:

        * recorded ``contradicts`` edges — the store already judged these;
        * a direct scan for same-slot/different-object facts, because the store's
          detector only fires at *write* time, so facts written before a slot change
          can share a slot while carrying no edge. Linking those is the same error the
          edge would have been flagged for, just not yet caught.

        Both are read rather than re-derived from the subject/predicate alone: "same
        subject and predicate" is also true of a normal progression over time, and
        excluding those would delete the ``before`` spine along with it.
        """
        pairs = {
            frozenset((row["src_fact"], row["dst_fact"]))
            for row in self.db.connection.execute(
                "SELECT src_fact, dst_fact FROM edges WHERE etype = 'contradicts'"
                " AND state = 'active'"
            ).fetchall()
        }
        rows = self.db.connection.execute(
            "SELECT a.id AS a_id, b.id AS b_id FROM facts a JOIN facts b"
            " ON a.project_id = b.project_id"
            " AND a.subject_norm = b.subject_norm"
            " AND a.predicate_norm = b.predicate_norm"
            " AND a.id < b.id"
            " WHERE a.object_norm != '' AND b.object_norm != ''"
            " AND a.object_norm != b.object_norm"
            " AND substr(COALESCE(a.valid_from,''),1,10) = substr(COALESCE(b.valid_from,''),1,10)"
            " AND a.lifecycle = 'active' AND b.lifecycle = 'active'"
            " AND a.validity = 'valid' AND b.validity = 'valid'"
        ).fetchall()
        for row in rows:
            pairs.add(frozenset((row["a_id"], row["b_id"])))
        return pairs

    def _closest(self, ordered: Sequence[Fact]) -> list[Fact]:
        """Keep the temporally densest run of facts for a hub anchor.

        Taking the first ``hub_cap`` facts would bias every edge towards the start of
        the corpus, so the kept window is the one with the smallest span — the facts
        that were actually being discussed together.
        """
        if len(ordered) <= self.hub_cap:
            return list(ordered)
        best_start = 0
        best_span = None
        for start in range(0, len(ordered) - self.hub_cap + 1):
            window = ordered[start : start + self.hub_cap]
            first = _day(window[0].valid_from)
            last = _day(window[-1].valid_from)
            span = abs((last - first).days) if first and last else 10**6
            if best_span is None or span < best_span:
                best_span = span
                best_start = start
        return list(ordered[best_start : best_start + self.hub_cap])

    def _is_linkable(self, fact: Fact) -> bool:
        return (
            fact.lifecycle is Lifecycle.ACTIVE
            and fact.validity is Validity.VALID
            and fact.visibility is Visibility.NORMAL
        )

    def _within_window(self, left: Fact, right: Fact) -> bool:
        left_day, right_day = _day(left.valid_from), _day(right.valid_from)
        if left_day is None or right_day is None:
            # No dates means no way to judge proximity. Linking anyway would connect
            # everything undated to everything else.
            return False
        return abs((left_day - right_day).days) <= self.entity_window_days

    @staticmethod
    def _anchor_overlap(left: Fact, right: Fact) -> int:
        left_anchors = {a.strip().lower() for a in left.entity_anchors if a.strip()}
        right_anchors = {a.strip().lower() for a in right.entity_anchors if a.strip()}
        return len(left_anchors & right_anchors)

    def _entity_confidence(self, left: Fact, right: Fact, overlap: int) -> float:
        left_day, right_day = _day(left.valid_from), _day(right.valid_from)
        gap = abs((left_day - right_day).days) if left_day and right_day else 0
        proximity = 1.0 - (gap / max(self.entity_window_days, 1)) * 0.5
        shared = min(overlap, 3) / 3.0
        # Capped below 1.0: a shared anchor is correlation, not identity. Only an
        # explicit ``same_entity`` assertion may claim certainty, and nothing
        # currently produces one.
        return round(min(0.9, 0.35 + proximity * 0.4 + shared * 0.25), 4)

    # --------------------------------------------------------------- ordering

    def propose_ordering(self, facts: Sequence[Fact]) -> list[EdgeProposal]:
        """Link a fact to its immediate predecessor on the same slot.

        ``before`` is the temporal spine of a project's history: it is what lets an
        expansion answer "what led to this" without a second recall pass. Only the
        adjacent pair is linked so the edge set stays linear rather than quadratic.
        """
        buckets: dict[tuple[str, str, str], list[Fact]] = defaultdict(list)
        for fact in facts:
            if not self._is_linkable(fact) or not fact.subject_norm:
                continue
            buckets[(fact.project_id, fact.subject_norm, fact.predicate_norm)].append(fact)

        proposals: list[EdgeProposal] = []
        for key in sorted(buckets):
            group = buckets[key]
            if len(group) < 2:
                continue
            ordered = sorted(group, key=_fact_order)
            for earlier, later in zip(ordered, ordered[1:]):
                if earlier.fact_id == later.fact_id:
                    continue
                if (earlier.valid_from or "") == (later.valid_from or ""):
                    # Same day on the same slot is the dedup key's identity: these are
                    # a merge or a contradiction, not a sequence.
                    continue
                proposals.append(
                    EdgeProposal(
                        src_fact=earlier.fact_id,
                        dst_fact=later.fact_id,
                        etype="before",
                        confidence=0.8,
                        evidence_ref=_evidence(earlier) or _evidence(later),
                    )
                )
        return proposals


def dangling_edges(store: FactStore) -> list[dict[str, object]]:
    """Edges citing a block that no longer exists — a *source-change* defect.

    Two different things used to be counted here, and conflating them hid a write-path
    bug behind a source-change metric:

    * a cited block that vanished from ``fact_sources`` — the source changed under the
      edge (this function);
    * an edge written with no ``evidence_ref`` at all — the writer never cited anything
      (``unreferenced_edges``).

    Only the first is what "悬空边" means, so only the first is gated. The second is
    reported separately and is expected to be zero.
    """
    known = {
        row["block_id"]
        for row in store.db.connection.execute("SELECT block_id FROM fact_sources").fetchall()
    }
    return [
        dict(row)
        for row in _active_edges(store)
        if row["evidence_ref"] and row["evidence_ref"] not in known
    ]


def unreferenced_edges(store: FactStore) -> list[dict[str, object]]:
    """Active edges that cite no block at all — a *write-path* defect.

    Every edge type must be citeable, so this list being non-empty always means a writer
    bypassed ``record_edge``'s evidence argument. It is not repaired by relinking,
    because there is nothing to relink to.
    """
    return [dict(row) for row in _active_edges(store) if not row["evidence_ref"]]


def _active_edges(store: FactStore) -> list:
    return store.db.connection.execute(
        "SELECT e.id, e.src_fact, e.dst_fact, e.etype, e.evidence_ref FROM edges e"
        " WHERE e.state = 'active'"
    ).fetchall()


def stale_edges(store: FactStore) -> list[str]:
    """Edge ids touching a fact that is no longer active and valid.

    The design says endpoint invalidation turns an edge ``stale`` rather than deleting
    it, so the graph stays explainable. This is what applies that rule.
    """
    rows = store.db.connection.execute(
        "SELECT e.id FROM edges e"
        " JOIN facts s ON s.id = e.src_fact"
        " JOIN facts d ON d.id = e.dst_fact"
        " WHERE e.state = 'active'"
        " AND (s.lifecycle != 'active' OR s.validity != 'valid'"
        "      OR d.lifecycle != 'active' OR d.validity != 'valid')"
    ).fetchall()
    return [row["id"] for row in rows]


def mark_stale(store: FactStore) -> int:
    """Flip edges touching inactive endpoints to ``stale``. Returns how many."""
    ids = stale_edges(store)
    if not ids:
        return 0
    placeholders = ",".join("?" for _ in ids)
    with store.db.transaction() as connection:
        connection.execute(
            f"UPDATE edges SET state = 'stale' WHERE id IN ({placeholders})", ids
        )
    return len(ids)