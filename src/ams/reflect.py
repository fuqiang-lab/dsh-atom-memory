"""The induction pipeline that produces L4 views (design §7).

§7 gives six stages:

    事件聚类 → 模式识别 → 归因（causal / correlation / speculative）→ 泛化表述 →
    证据绑定 → 状态晋级

Written as functions rather than one pass, because the interesting decisions are in the
middle: *what* counts as a repetition, and *how strongly* the system may say two things are
related. Those have to be answerable separately and inspectably — a pipeline that returns
"here is your lesson" cannot be audited.

**Nothing here calls an LLM.** No prose is generated: a view's ``claim`` is a template with
slots, and the slots are filled from the evidence at query time. That is what makes
re-running an induction cheap enough to use as the P4 measurement, and honest enough to
call a rebuild of the same view.

``cluster_events``
    Groups facts by the semantic slot that makes them the same subject of discussion:
    project + subject + predicate. This is the dedup key's slot (G6) on purpose — a
    "pattern" the write path would have merged into one fact is not a pattern.
``detect_patterns``
    A cluster is a pattern only if it recurs. One occurrence is a case, not a practice.
``attribute``
    Three levels, weakest by default. ``causal`` requires an ordering the store recorded;
    ``correlation`` requires the facts to sit on the slot at different times; everything
    else is speculative. Guessing upwards is the failure §7 names: 归因谬误 → 经验误导.
``generalise``
    The skeleton: slots and no values, so it cannot claim anything the evidence does not
    supply.
``bind_evidence``
    Fact ids only, never text, never a fact that is not live.
``promote``
    Status from recurrence, capped by attribution. A coincidence repeated twenty times is
    still a coincidence.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from ams.errors import SchemaError
from ams.models.fact import Fact, FactType, Lifecycle, Validity, Visibility
from ams.store import FactStore, now_iso
from ams.views import (
    MATURE_OCCURRENCES,
    Attribution,
    Inducer,
    View,
    ViewKind,
    ViewStatus,
    new_view,
)

# Two observations is the smallest number that can be called a repetition at all.
MIN_OCCURRENCES = MATURE_OCCURRENCES

# §7's ladder: occurrences -> status -> maturity. Deliberately conservative. The cost of
# under-promoting a lesson is that nobody reads it; the cost of over-promoting one is that
# it silently becomes policy.
PROMOTION_LADDER: tuple[tuple[int, ViewStatus, int], ...] = (
    (2, ViewStatus.CANDIDATE, 0),
    (3, ViewStatus.REFERENCE, 1),
    (5, ViewStatus.RECOMMENDED, 2),
    (8, ViewStatus.DEFAULT, 3),
    (13, ViewStatus.MANDATORY, 4),
)
_STATUS_ORDER = (
    ViewStatus.CANDIDATE,
    ViewStatus.REFERENCE,
    ViewStatus.RECOMMENDED,
    ViewStatus.DEFAULT,
    ViewStatus.MANDATORY,
)
# Attribution caps the ladder. Only an asserted cause may reach ``mandatory``; a
# correlation stops at ``recommended`` however often it repeats, and a speculation never
# leaves ``candidate``.
ATTRIBUTION_CEILING: dict[Attribution, ViewStatus] = {
    Attribution.SPECULATIVE: ViewStatus.CANDIDATE,
    Attribution.CORRELATION: ViewStatus.RECOMMENDED,
    Attribution.CAUSAL: ViewStatus.MANDATORY,
}
# Fact types that mean "this went wrong", the raw material of a lesson. Progress facts are
# absent on purpose: a status update is not a lesson.
DISTRESS_TYPES = frozenset({FactType.RISK, FactType.BLOCKER, FactType.CANCELLED})
# Fact types that describe a way of doing things.
PLAYBOOK_TYPES = frozenset({FactType.DECISION, FactType.PLAN})
# Fact types that are only ever a status update. A slot made entirely of these is a
# timeline, and its view is a skeleton the live path recomputes (§7), not a lesson.
PROGRESS_TYPES = frozenset({FactType.PROGRESS, FactType.DISCUSSION})
# Edges that assert an ordering or a cause, as opposed to observing one.
ASSERTED_EDGES = ("depends_on", "supersedes")


@dataclass(frozen=True, slots=True)
class Slot:
    """The unit of clustering: what makes two facts the same subject of discussion."""

    project_id: str
    subject_norm: str
    predicate_norm: str

    def as_dict(self) -> dict[str, str]:
        return {
            "project_id": self.project_id,
            "subject": self.subject_norm,
            "predicate": self.predicate_norm,
        }


@dataclass(frozen=True, slots=True)
class Pattern:
    """A slot that recurs, with the facts that recurred in it."""

    slot: Slot
    facts: tuple[Fact, ...]
    attribution: Attribution
    kind: ViewKind

    @property
    def occurrences(self) -> int:
        return len(self.facts)

    @property
    def fact_ids(self) -> tuple[str, ...]:
        return tuple(fact.fact_id for fact in self.facts)


# ------------------------------------------------------------------ stage one


def cluster_events(store: FactStore, *, project_id: str | None = None) -> dict[Slot, list[Fact]]:
    """Group live facts by their semantic slot.

    Only ``active``/``valid``/``normal`` facts take part: a lesson derived from a fact the
    reader may not rely on is not a lesson, and a tombstoned fact must never come back as
    an induction. Facts with no subject are excluded rather than pooled into one empty slot,
    which would turn every slotless fact into a single giant "pattern".
    """
    rows = store.db.connection.execute(
        "SELECT * FROM facts WHERE lifecycle = 'active' AND validity = 'valid'"
        " AND visibility = 'normal' AND subject_norm != ''"
        " ORDER BY valid_from, statement, id"
    ).fetchall()
    clusters: dict[Slot, list[Fact]] = defaultdict(list)
    for row in rows:
        fact = store._row_to_fact(row)
        if project_id is not None and fact.project_id != project_id:
            continue
        clusters[Slot(fact.project_id, fact.subject_norm, fact.predicate_norm)].append(fact)
    return dict(clusters)


# ------------------------------------------------------------------ stage two


def detect_patterns(
    store: FactStore,
    clusters: Mapping[Slot, Sequence[Fact]],
    *,
    min_occurrences: int = MIN_OCCURRENCES,
) -> list[Pattern]:
    """Keep the clusters that recur, strongest first.

    "Recur" means two facts that are not the same observation. Facts the dedup key merged
    are already one fact, so any two facts on a slot were observed separately; what still
    has to be excluded is *same day, same slot, same object*, which is a restatement.
    """
    patterns: list[Pattern] = []
    for slot in sorted(clusters, key=lambda s: (s.project_id, s.subject_norm, s.predicate_norm)):
        distinct = _distinct_observations(clusters[slot])
        if len(distinct) < min_occurrences:
            continue
        kind = _kind_for(distinct)
        if kind is None:
            continue
        patterns.append(
            Pattern(
                slot=slot,
                facts=tuple(distinct),
                attribution=attribute(store, distinct),
                kind=kind,
            )
        )
    patterns.sort(key=lambda pattern: (-pattern.occurrences, pattern.slot.subject_norm))
    return patterns


def _distinct_observations(facts: Sequence[Fact]) -> list[Fact]:
    seen: set[tuple[str, str]] = set()
    kept: list[Fact] = []
    for fact in facts:
        key = ((fact.valid_from or "")[:10], fact.object_norm)
        if key in seen:
            continue
        seen.add(key)
        kept.append(fact)
    return kept


def _kind_for(facts: Sequence[Fact]) -> ViewKind | None:
    """Which kind of view a recurring slot deserves, if any.

    Distress recurring on one slot is a lesson; decisions recurring on it are a playbook;
    plain progress recurring on it is a timeline *skeleton*.

    The third case is easy to get wrong in both directions. Excluding it leaves
    ``ViewKind.PROGRESS`` declared in the schema, registered in the inducers and given a
    refresh budget, with no way to ever produce one — a state the system can represent and
    never enter. Including it unconditionally floods L4 with restatements of L1. The line
    taken here is §7's own: a progress view stores only a skeleton and the live path
    recomputes the state, so its refresh budget is zero days. It is a same-day cache of a
    derivation, not a claim about the project, which is exactly what makes it safe to
    produce for any slot that recurs.
    """
    types = {fact.fact_type for fact in facts}
    if types & DISTRESS_TYPES:
        return ViewKind.LESSON
    if types & PLAYBOOK_TYPES:
        return ViewKind.PLAYBOOK
    if types <= set(PROGRESS_TYPES):
        return ViewKind.PROGRESS
    return None


# ---------------------------------------------------------------- stage three


def attribute(store: FactStore, facts: Sequence[Fact]) -> Attribution:
    """How strongly the store's own records support a relation between these facts.

    Three levels, no optimism:

    * ``causal`` — an ordering or dependency was *asserted*: a ``depends_on`` or
      ``supersedes`` edge joins the facts. This is the only path to a causal claim, and it
      is a claim someone made, not one the pipeline invented.
    * ``correlation`` — the facts share a slot at different times. They describe the same
      thing at different moments, which is a correlation and nothing more.
    * ``speculative`` — everything else.

    The weakest is the default because §7 names 归因谬误 as a failure mode: an experience
    presented as causal when it was merely adjacent misleads exactly the reader who trusts
    it most.
    """
    if asserted_ordering(store, [fact.fact_id for fact in facts]):
        return Attribution.CAUSAL
    days = {(fact.valid_from or "")[:10] for fact in facts if fact.valid_from}
    if len(days) >= 2:
        return Attribution.CORRELATION
    return Attribution.SPECULATIVE


def asserted_ordering(store: FactStore, fact_ids: Sequence[str]) -> bool:
    """Whether a recorded edge asserts an order among these facts.

    Read from the edge table rather than re-derived from timestamps: two facts happening in
    sequence is an observation, while an edge of type ``depends_on`` is a statement that one
    needed the other. Only the second justifies a causal level.
    """
    if len(fact_ids) < 2:
        return False
    marks = ",".join("?" for _ in fact_ids)
    types = ",".join("?" for _ in ASSERTED_EDGES)
    row = store.db.connection.execute(
        f"SELECT 1 FROM edges WHERE etype IN ({types})"
        f" AND src_fact IN ({marks}) AND dst_fact IN ({marks}) LIMIT 1",
        (*ASSERTED_EDGES, *fact_ids, *fact_ids),
    ).fetchone()
    return row is not None


# ----------------------------------------------------------------- stage four


def generalise(pattern: Pattern) -> str:
    """The claim skeleton: slots, no values, no verb that asserts an outcome.

    The wording is chosen so filling the slots produces a statement about the *evidence*
    rather than a conclusion. "在 {predicate} 上出现 {n} 次" can be checked against the
    facts; "X 导致 Y" cannot.
    """
    skeleton = {
        ViewKind.LESSON: "{subject} 在 {predicate} 上反复出现 {n} 次，涉及 {object}",
        ViewKind.PLAYBOOK: "{subject} 的 {predicate} 走过 {n} 次同样的顺序，涉及 {object}",
        ViewKind.PROGRESS: "{subject} 的 {predicate} 有 {n} 条状态记录，涉及 {object}",
    }[pattern.kind]
    if pattern.attribution is Attribution.CAUSAL:
        # Only an asserted relation gets a causal verb, and even then the claim names the
        # slot instead of asserting an outcome.
        skeleton = skeleton.replace("涉及 {object}", "与 {object} 之间有显式依赖边")
    return skeleton


# ---------------------------------------------------------------- stage five


def bind_evidence(pattern: Pattern) -> tuple[str, ...]:
    """The fact ids backing the claim. Ids only: a view never stores the text."""
    return tuple(
        fact.fact_id
        for fact in pattern.facts
        if fact.lifecycle is Lifecycle.ACTIVE
        and fact.validity is Validity.VALID
        and fact.visibility is Visibility.NORMAL
        and fact.sources
    )


# ----------------------------------------------------------------- stage six


def promote(pattern: Pattern) -> tuple[ViewStatus, int]:
    """Status and maturity from recurrence, capped by attribution.

    The cap carries the §7 rule that matters: a coincidence repeated twenty times is a
    coincidence repeated twenty times, and promoting it to ``default`` would turn an
    accident into a policy.
    """
    status, maturity = ViewStatus.CANDIDATE, 0
    for threshold, rung, level in PROMOTION_LADDER:
        if pattern.occurrences >= threshold:
            status, maturity = rung, level
    ceiling = ATTRIBUTION_CEILING[pattern.attribution]
    if _STATUS_ORDER.index(status) > _STATUS_ORDER.index(ceiling):
        status = ceiling
        maturity = min(maturity, _STATUS_ORDER.index(ceiling))
    return status, maturity


def consolidate(store: FactStore, *, project_id: str | None = None) -> list[View]:
    """Run the whole pipeline and return the views the memory now supports.

    Storing is left to the caller: this decides what the evidence supports, ``ams.views.save``
    decides whether it may be stored. Keeping them apart lets an induction be inspected
    before it becomes part of the memory, which is what makes the P4 measurement possible
    on a live store without writing to it.
    """
    views: list[View] = []
    for pattern in detect_patterns(store, cluster_events(store, project_id=project_id)):
        evidence = bind_evidence(pattern)
        if not evidence:
            continue
        status, maturity = promote(pattern)
        dates = sorted(fact.valid_from for fact in pattern.facts if fact.valid_from)
        views.append(
            new_view(
                pattern.kind,
                claim=generalise(pattern),
                evidence_facts=evidence,
                project_id=pattern.slot.project_id,
                status=status,
                maturity=maturity,
                attribution=pattern.attribution,
                occurrences=pattern.occurrences,
                # The window's start is semantic and stored; its end is the freshness
                # deadline, which ``new_view`` derives from the kind's refresh rate.
                coverage_start=dates[0][:10] if dates else None,
                derivation=pattern.slot.as_dict(),
            )
        )
    return views


def consolidate_and_save(store: FactStore, *, project_id: str | None = None) -> list[View]:
    """``consolidate`` plus persistence, replacing a view of the same slot in place.

    Idempotent: the view id is derived from the slot, so re-running an induction updates the
    existing view instead of accumulating duplicates of it.
    """
    from ams import views as view_store

    saved: list[View] = []
    existing = {_slot_key(view.derivation): view for view in view_store.all_views(store)}
    for view in consolidate(store, project_id=project_id):
        previous = existing.get(_slot_key(view.derivation))
        if previous is not None:
            view = new_view(
                view.kind,
                claim=view.claim,
                evidence_facts=view.evidence_facts,
                view_id=previous.view_id,
                project_id=view.project_id,
                status=view.status,
                maturity=view.maturity,
                counter_facts=previous.counter_facts,
                attribution=view.attribution,
                occurrences=view.occurrences,
                coverage_start=view.coverage_start,
                version=previous.version + 1,
                derivation=view.derivation,
            )
        view_store.save(store, view)
        saved.append(view)
    return saved


def _slot_key(derivation: Mapping[str, object]) -> tuple[str, str, str]:
    return (
        str(derivation.get("project_id", "")),
        str(derivation.get("subject", "")),
        str(derivation.get("predicate", "")),
    )


# ------------------------------------------------------------------ inducers


def induce_by_slot(store: FactStore, derivation: Mapping[str, object]) -> tuple[str, ...]:
    """Replay one view: the evidence the slot produces *now*.

    This is what invariant 6 means for a view. The derivation parameters name a slot, so
    the live path recomputes that slot's pattern from the current fact table. If the answer
    differs from what the view stored, the view describes a memory state that is over.
    """
    try:
        slot = Slot(
            project_id=str(derivation["project_id"]),
            subject_norm=str(derivation["subject"]),
            predicate_norm=str(derivation["predicate"]),
        )
    except KeyError as exc:
        raise SchemaError(f"view derivation is missing {exc} and cannot be replayed") from exc

    facts = cluster_events(store, project_id=slot.project_id).get(slot, [])
    for pattern in detect_patterns(store, {slot: facts}):
        return bind_evidence(pattern)
    return ()


def inducers() -> dict[ViewKind, Inducer]:
    """The inducer registry.

    All three kinds replay through the same slot lookup, because a view's derivation names
    a slot rather than a procedure. When an induction grows a parameter that is not a slot,
    this is the place that has to change.
    """
    return {
        ViewKind.LESSON: induce_by_slot,
        ViewKind.PLAYBOOK: induce_by_slot,
        ViewKind.PROGRESS: induce_by_slot,
    }


# ------------------------------------------------------- next step (§7), live
#
# §7's fourth variable, 下一步, is derived here and is **not a stored view** — a decision worth
# stating because the opposite was implemented, measured and reverted.
#
# What makes L1-L4 views work is that a view and the live path are *the same derivation*
# replayed: the view stores a slot, ``views.check`` replays that slot, and agreement proves
# the view has not rotted (invariant 6). A next step has no such derivation. "What is blocked
# and what is ready" is a query over the whole project, not a slot, so a stored next-step view
# would have exactly one honest justification — that a snapshot of the dependency skeleton was
# current at ``coverage_end`` — and no way to prove it still is. Measured on ``synthetic-v0``
# it failed the P4 reproducibility gate outright: 396 evidence facts stored, and the replayed
# answer disagreed as soon as any fact moved.
#
# Serving it live is §7's own instruction for this variable ("实时判定阻塞"). The cost is two
# indexed queries over one project, the same order as a retrieval; storing it would buy the
# scheduler problem P4 already decided against.

# Movable work: what a "next step" could actually be.
MOVABLE_TYPES = frozenset({FactType.PLAN, FactType.PROGRESS, FactType.DECISION})

# A ``blocker``-typed fact says something is stuck; a ``risk``-typed fact says something *might*
# go wrong. Reporting both as "blocked" overstates the project, and on a corpus where risks are
# how concerns get recorded it simply copies the fact table into the answer — the first version
# of this listed three risks as three blockers. A risk becomes blocking only when an edge says
# something already ``depends_on`` it.
_BLOCKING_SQL = (
    "(f.fact_type = ?"
    " OR (f.fact_type = ? AND EXISTS (SELECT 1 FROM edges e WHERE e.dst_fact = f.id"
    "   AND e.etype = 'depends_on' AND e.state = 'active')))"
)
_READY_SQL = (
    f"f.fact_type IN ({','.join('?' for _ in MOVABLE_TYPES)})"
    " AND NOT EXISTS (SELECT 1 FROM edges e WHERE e.dst_fact = f.id"
    "   AND e.etype = 'depends_on' AND e.state = 'active')"
)


@dataclass(frozen=True, slots=True)
class NextStep:
    """What blocks a project, and what is ready to move.

    Both halves, because either alone lies: blockers alone suggest "you can do nothing", ready
    work alone suggests "nothing is in the way". Carrying both is what lets the caller decide
    which to present.
    """

    project_id: str
    blocked: tuple[Fact, ...] = ()
    ready: tuple[Fact, ...] = ()

    @property
    def evidence(self) -> tuple[str, ...]:
        return tuple(fact.fact_id for fact in (*self.blocked, *self.ready))

    @property
    def is_empty(self) -> bool:
        return not self.blocked and not self.ready

    def as_dict(self) -> dict[str, object]:
        return {
            "project_id": self.project_id,
            "blocked": [
                {"fact_id": fact.fact_id, "statement": fact.statement, "type": str(fact.fact_type)}
                for fact in self.blocked
            ],
            "ready": [
                {"fact_id": fact.fact_id, "statement": fact.statement, "type": str(fact.fact_type)}
                for fact in self.ready
            ],
        }


def next_step(store: FactStore, project_id: str, *, now: str | None = None) -> NextStep:
    """The live derivation of §7's fourth variable, for one project.

    Three rules, each of which exists because the obvious version returns nonsense:

    * only *live* facts count — an expired or superseded blocker is a state the project has
      already escaped, and reporting it as current is the most misleading thing a "what's next"
      answer can do;
    * a fact something ``depends_on`` is not ready, because the dependency is the reason it is
      not next;
    * facts with no subject are excluded — the slot is what makes the claim checkable.

    Always returns a value, possibly empty. Unlike a view, "nothing to report" is a valid answer
    here rather than a reason to have no answer at all.
    """
    # Compare at day granularity: ``valid_from`` is stored as a date (``2026-12-08``) while a
    # caller-supplied ``now`` is a timestamp, and ``'2026-12-08' <= '2026-12-08T00:00:00Z'`` is
    # False — so a timestamp comparison silently excluded every fact created on the current
    # day. Slicing to ten characters makes both sides the same type of thing.
    today = (now or now_iso())[:10]
    blocked = _live_facts(
        store,
        "AND " + _BLOCKING_SQL,
        [str(FactType.BLOCKER), str(FactType.RISK)],
        project_id=project_id,
        now=today,
    )
    ready = _live_facts(
        store,
        "AND " + _READY_SQL,
        [str(kind) for kind in sorted(MOVABLE_TYPES)],
        project_id=project_id,
        now=today,
    )
    return NextStep(project_id=project_id, blocked=tuple(blocked), ready=tuple(ready))


def _live_facts(
    store: FactStore,
    condition: str,
    params: Sequence[str],
    *,
    project_id: str,
    now: str,
) -> list[Fact]:
    """Live, visible, slotted, *unexpired* facts of one project matching ``condition``.

    The clock is a predicate here, not a post-filter. Expiry is derived and never stored
    (§3.1), so the three state columns alone do not answer "is this still true" — a plan
    whose ``valid_to`` has passed is still ``active``/``valid``/``normal`` in the table. The
    first version of this function filtered only those three columns and reported escaped
    blockers as current, which is the single most misleading thing a "what is next" answer can
    do; the integration test for it failed with exactly one stale row.

    Ordered by content rather than by id so the same store yields the same list twice: a
    "next step" that reshuffles between two identical calls is one nobody trusts.
    """
    rows = store.db.connection.execute(
        "SELECT f.* FROM facts f WHERE f.project_id = ? AND f.subject_norm != ''"
        " AND f.lifecycle = 'active' AND f.validity = 'valid' AND f.visibility = 'normal'"
        " AND (f.valid_to IS NULL OR f.valid_to = '' OR f.valid_to > ?)"
        " AND (f.valid_from IS NULL OR f.valid_from = '' OR f.valid_from <= ?)"
        f" {condition} ORDER BY f.valid_from, f.statement, f.id",
        (project_id, now, now, *params),
    ).fetchall()
    return [store._row_to_fact(row) for row in rows]
