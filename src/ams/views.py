"""L4 derived views: a recipe plus evidence ids, never a stored answer (design §7).

The whole point of the view layer is to answer "what have we learned about this project"
without re-reading every fact, and the whole risk is that a cached answer stays cached
after the facts behind it changed. §7 removes the risk by construction rather than by
invalidation bookkeeping:

    views store only evidence ids and version metadata, never the generated prose.

So a view is a *skeleton* — a claim template with slots — plus the ids of the facts that
fill it. Prose is synthesized at query time from those facts, which means a view can only
ever be wrong about *which* facts support it, never about *what they say*.

**Invariant 6 is the load-bearing one here.** Every derived view must be reproducible by
the live path. That is checked, not assumed: ``derivation`` holds the parameters the
induction ran with, and ``check()`` replays it, so a view whose evidence no longer matches
what the live path would produce is reported as ``NOT_REPRODUCIBLE`` instead of served.
Without the replay, "the view is derived" would be a claim about the past.

Two rules are enforced at write time because they are cheap to check and expensive to
discover later:

* a claim with no slot is not a skeleton, it is a stored assertion — rejected;
* fewer than two occurrences is a single case (个案), which §7 says may not be called a
  mature practice — so it is pinned to ``candidate`` at maturity 0.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Callable, Iterable, Mapping, Sequence

from ams.errors import SchemaError
from ams.models.fact import Lifecycle, Validity, Visibility  # noqa: F401  (axis names document the queries)
from ams.store import FactStore, now_iso

# Slots look like ``{project}`` or ``{n}``. A claim without one has nothing to synthesize
# from evidence, which means it is asserting content rather than describing where to find
# it.
_SLOT = re.compile(r"\{[a-z_][a-z0-9_]*\}")


class ViewKind(StrEnum):
    LESSON = "lesson"
    PLAYBOOK = "playbook"
    PROGRESS = "progress"


class ViewStatus(StrEnum):
    """§7's promotion ladder, plus the two ways a view stops being served."""

    CANDIDATE = "candidate"
    REFERENCE = "reference"
    RECOMMENDED = "recommended"
    DEFAULT = "default"
    MANDATORY = "mandatory"
    INVALID = "invalid"
    SUPERSEDED = "superseded"


class Attribution(StrEnum):
    """§7's three levels. Only ``causal`` may be described as a cause."""

    CAUSAL = "causal"
    CORRELATION = "correlation"
    SPECULATIVE = "speculative"


# The point at which a view stops being a single case and may be called a practice (§7).
MATURE_OCCURRENCES = 2
MATURITY_MAX = 4

# How long an induction may be served before it must be rerun, per §7's table of refresh
# rates: "经验教训（慢）天级刷新", "流程（慢）天级刷新", "项目进度（快）只存骨架，实时重算".
#
# This is what ``coverage_end`` means. §7 says serving checks "coverage_end 未超期", so the
# column is a *deadline*, not the last date of evidence: a view whose evidence window ended
# yesterday can still be perfectly true today. ``coverage_start`` is the semantic start of
# the window; its end needs no column, because recomputing it from the evidence is both
# cheaper and harder to get out of sync than storing it.
REFRESH_DAYS: dict[ViewKind, int] = {
    ViewKind.LESSON: 1,
    ViewKind.PLAYBOOK: 1,
    ViewKind.PROGRESS: 0,
}

DEAD_STATUSES = (ViewStatus.INVALID, ViewStatus.SUPERSEDED)


class ViewState(StrEnum):
    """Why a view may or may not be served right now."""

    USABLE = "usable"
    EMPTY = "empty"
    STALE_STATUS = "stale_status"
    EXPIRED = "expired"
    EVIDENCE_GONE = "evidence_gone"
    NOT_REPRODUCIBLE = "not_reproducible"
    UNVERIFIABLE = "unverifiable"


@dataclass(frozen=True, slots=True)
class View:
    """One derived view: a claim skeleton bound to the facts that support it."""

    view_id: str
    kind: ViewKind
    claim: str
    evidence_facts: tuple[str, ...]
    project_id: str = ""
    status: ViewStatus = ViewStatus.CANDIDATE
    maturity: int = 0
    counter_facts: tuple[str, ...] = ()
    attribution: Attribution = Attribution.SPECULATIVE
    occurrences: int = 0
    coverage_start: str | None = None
    coverage_end: str | None = None
    consolidated_at: str = ""
    version: int = 1
    derivation: Mapping[str, object] = field(default_factory=dict)

    @property
    def is_single_case(self) -> bool:
        return self.occurrences < MATURE_OCCURRENCES

    @property
    def slots(self) -> tuple[str, ...]:
        return tuple(sorted({match[1:-1] for match in _SLOT.findall(self.claim)}))


def new_view(kind: ViewKind, *, claim: str, evidence_facts: Iterable[str], **kwargs) -> View:
    """Build a view with an id, existing evidence and the right maturity defaults."""
    facts = tuple(dict.fromkeys(evidence_facts))
    occurrences = int(kwargs.pop("occurrences", len(facts)))
    status = kwargs.pop("status", None)
    maturity = kwargs.pop("maturity", None)
    if occurrences < MATURE_OCCURRENCES:
        # §7: "复现次数 < 2 的只能叫个案，不得称为成熟做法". Pinning both fields here means
        # a caller cannot promote a single observation by passing a nicer status.
        status = ViewStatus.CANDIDATE
        maturity = 0
    consolidated = kwargs.pop("consolidated_at", now_iso())
    if kwargs.get("coverage_end") is None:
        # Derived rather than required: every caller would otherwise have to remember its
        # own refresh budget, and the one that forgets would never expire.
        kwargs["coverage_end"] = freshness_end(kind, consolidated)
    return View(
        view_id=kwargs.pop("view_id", f"v_{uuid.uuid4().hex[:16]}"),
        kind=kind,
        claim=claim,
        evidence_facts=facts,
        status=status if status is not None else ViewStatus.CANDIDATE,
        maturity=maturity if maturity is not None else 0,
        occurrences=occurrences,
        consolidated_at=consolidated,
        **kwargs,
    )


def freshness_end(kind: ViewKind, consolidated_at: str) -> str:
    """The date after which this kind of view must be rerun."""
    from datetime import date, timedelta

    try:
        base = date.fromisoformat(consolidated_at[:10])
    except ValueError:
        base = date.today()
    return (base + timedelta(days=REFRESH_DAYS.get(kind, 1))).isoformat()


# ----------------------------------------------------------------------- storage


def save(store: FactStore, view: View) -> str:
    """Persist a view, replacing any previous version of the same id.

    Refuses to store something that is not a view: a claim with no slot asserts content
    instead of pointing at it, and a view with no evidence would be an unbacked claim
    (invariant 5's analogue for L4).
    """
    if not _SLOT.search(view.claim):
        raise SchemaError(
            "a view claim must be a skeleton with at least one {slot}; storing a finished"
            " sentence would put generated prose in L4"
        )
    if not view.evidence_facts:
        raise SchemaError(f"view {view.view_id} has no evidence and cannot be stored")

    with store.db.transaction() as connection:
        connection.execute(
            "INSERT INTO views (id, kind, project_id, status, maturity, claim, evidence_facts,"
            " counter_facts, attribution, occurrences, coverage_start, coverage_end,"
            " consolidated_at, version, created_at, derivation)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT(id) DO UPDATE SET kind = excluded.kind,"
            " project_id = excluded.project_id, status = excluded.status,"
            " maturity = excluded.maturity, claim = excluded.claim,"
            " evidence_facts = excluded.evidence_facts,"
            " counter_facts = excluded.counter_facts, attribution = excluded.attribution,"
            " occurrences = excluded.occurrences,"
            " coverage_start = excluded.coverage_start, coverage_end = excluded.coverage_end,"
            " consolidated_at = excluded.consolidated_at, version = excluded.version,"
            " derivation = excluded.derivation",
            (
                view.view_id,
                str(view.kind),
                view.project_id,
                str(view.status),
                view.maturity,
                view.claim,
                json.dumps(list(view.evidence_facts)),
                json.dumps(list(view.counter_facts)),
                str(view.attribution),
                view.occurrences,
                view.coverage_start,
                view.coverage_end,
                view.consolidated_at,
                view.version,
                view.consolidated_at or now_iso(),
                json.dumps(dict(view.derivation), sort_keys=True),
            ),
        )
    return view.view_id


def get(store: FactStore, view_id: str) -> View | None:
    row = store.db.connection.execute("SELECT * FROM views WHERE id = ?", (view_id,)).fetchone()
    return _row_to_view(row) if row else None


def by_kind(
    store: FactStore,
    kind: ViewKind,
    *,
    project_id: str | None = None,
    statuses: Sequence[ViewStatus] | None = None,
) -> list[View]:
    sql = "SELECT * FROM views WHERE kind = ?"
    params: list[object] = [str(kind)]
    if project_id is not None:
        sql += " AND project_id = ?"
        params.append(project_id)
    if statuses:
        sql += f" AND status IN ({','.join('?' for _ in statuses)})"
        params.extend(str(status) for status in statuses)
    sql += " ORDER BY status, maturity DESC, consolidated_at DESC, id"
    return [_row_to_view(row) for row in store.db.connection.execute(sql, params).fetchall()]


def all_views(store: FactStore) -> list[View]:
    rows = store.db.connection.execute("SELECT * FROM views ORDER BY id").fetchall()
    return [_row_to_view(row) for row in rows]


def retire(store: FactStore, view_id: str, status: ViewStatus = ViewStatus.INVALID) -> bool:
    """Stop serving a view. Kept rather than deleted: a view has a history too."""
    with store.db.transaction() as connection:
        cursor = connection.execute(
            "UPDATE views SET status = ? WHERE id = ?", (str(status), view_id)
        )
    return bool(cursor.rowcount)


def push_evidence(
    store: FactStore, view_id: str, fact_ids: Iterable[str], *, counter: bool = False
) -> bool:
    """Record that the induction saw another supporting (or contradicting) fact.

    Evidence lists grow in place; ``occurrences`` follows the supporting count, because it
    is the number of independent observations of the pattern, not the number of facts.
    """
    view = get(store, view_id)
    if view is None:
        return False
    added = tuple(dict.fromkeys(fact_ids))
    if counter:
        merged = tuple(dict.fromkeys((*view.counter_facts, *added)))
        stamp = now_iso()
        updated = replace(
            view,
            counter_facts=merged,
            version=view.version + 1,
            consolidated_at=stamp,
            coverage_end=freshness_end(view.kind, stamp),
        )
    else:
        support = tuple(dict.fromkeys((*view.evidence_facts, *added)))
        updated = new_view(
            view.kind,
            claim=view.claim,
            evidence_facts=support,
            view_id=view.view_id,
            project_id=view.project_id,
            status=view.status,
            maturity=view.maturity,
            counter_facts=view.counter_facts,
            attribution=view.attribution,
            occurrences=len(support),
            coverage_start=view.coverage_start,
            version=view.version + 1,
            derivation=view.derivation,
        )
    save(store, updated)
    return True


# ---------------------------------------------------------------------- validity


@dataclass(frozen=True, slots=True)
class ViewCheck:
    """Whether one view may be served, and if not, which rule refused it."""

    view_id: str
    state: ViewState
    detail: str = ""
    missing: tuple[str, ...] = ()
    reproduced: tuple[str, ...] | None = None

    @property
    def usable(self) -> bool:
        return self.state is ViewState.USABLE


Inducer = Callable[[FactStore, Mapping[str, object]], Iterable[str]]


def check(
    store: FactStore,
    view: View,
    *,
    now: str | None = None,
    inducers: Mapping[ViewKind, Inducer] | None = None,
    verify: bool = True,
) -> ViewCheck:
    """Decide whether to serve the view, or fall through to the live path.

    The rules are ordered cheapest-first, and each has a different remedy:

    ``stale_status`` / ``empty``  — nothing to do but stop serving it.
    ``expired``                   — the induction is due again; rerun it.
    ``evidence_gone``             — the facts behind it are gone; rebuild or retire.
    ``not_reproducible``          — the live path no longer produces this view, which means
                                    the stored one describes a memory state that is over.
    ``unverifiable``              — no inducer was supplied, so reproducibility was not
                                    checked. Reported rather than treated as usable,
                                    because "we did not check" is not "it holds".

    ``verify=False`` skips the replay and treats everything above the replay as sufficient.
    That is the serving decision, not the governance one: the replay is what *proves* a
    view reproducible, and running it on every lookup would make reflection cost exactly
    what it replaces. What the hot path may skip is bounded by ``coverage_end`` — the
    deadline exists so that skipping has an expiry.
    """
    if view.status in DEAD_STATUSES:
        return ViewCheck(view.view_id, ViewState.STALE_STATUS, f"status={view.status}")
    if not view.evidence_facts:
        return ViewCheck(view.view_id, ViewState.EMPTY, "no evidence bound")
    if _expired(view, now):
        return ViewCheck(
            view.view_id, ViewState.EXPIRED, f"coverage_end={view.coverage_end} < {now}"
        )

    live = live_subset(store, view.evidence_facts)
    missing = tuple(fact_id for fact_id in view.evidence_facts if fact_id not in live)
    if missing:
        return ViewCheck(
            view.view_id,
            ViewState.EVIDENCE_GONE,
            f"{len(missing)} of {len(view.evidence_facts)} evidence facts are not live",
            missing=missing,
        )

    if not verify:
        return ViewCheck(view.view_id, ViewState.USABLE, "deadline and evidence only")

    if inducers is None:
        return ViewCheck(view.view_id, ViewState.UNVERIFIABLE, "no inducer supplied")

    inducer = inducers.get(view.kind)
    if inducer is None:
        return ViewCheck(view.view_id, ViewState.UNVERIFIABLE, f"no inducer for {view.kind}")

    reproduced = tuple(inducer(store, view.derivation))
    if set(reproduced) != set(view.evidence_facts):
        return ViewCheck(
            view.view_id,
            ViewState.NOT_REPRODUCIBLE,
            "the live path no longer produces this view's evidence",
            reproduced=reproduced,
        )
    return ViewCheck(view.view_id, ViewState.USABLE)


def serve(
    store: FactStore,
    kind: ViewKind,
    *,
    project_id: str | None = None,
    now: str | None = None,
    inducers: Mapping[ViewKind, Inducer] | None = None,
    verify: bool = True,
) -> tuple[View | None, ViewCheck | None]:
    """The first usable view of a kind, or ``(None, None)`` so the caller goes live.

    §7's rule: a hit returns; a miss or an expiry falls through to the live path, which is
    always allowed to rebuild the view. This function only decides *which* case it is —
    falling through is the caller's business, because only the caller knows what the live
    path is.
    """
    for view in by_kind(store, kind, project_id=project_id):
        verdict = check(store, view, now=now, inducers=inducers, verify=verify)
        if verdict.usable:
            return view, verdict
    return None, None


def _expired(view: View, now: str | None) -> bool:
    if not view.coverage_end:
        # No declared coverage means it never claimed to be current, which for a view is
        # the same as expired: there is nothing to compare against "now".
        return True
    today = (now or now_iso())[:10]
    return view.coverage_end[:10] < today


def live_subset(store: FactStore, fact_ids: Iterable[str]) -> frozenset[str]:
    """Which of these facts are still usable, in one query.

    Serving a view must not cost one query per evidence fact: a lesson backed by fifteen
    facts would be fifteen round trips to decide whether it may be shown, and the whole
    point of the view layer is that showing it is cheaper than re-deriving it.
    """
    ids = tuple(dict.fromkeys(fact_ids))
    if not ids:
        return frozenset()
    live: set[str] = set()
    for start in range(0, len(ids), 400):
        chunk = ids[start : start + 400]
        rows = store.db.connection.execute(
            "SELECT id FROM facts WHERE lifecycle = 'active' AND validity = 'valid'"
            f" AND visibility = 'normal' AND id IN ({','.join('?' for _ in chunk)})",
            chunk,
        ).fetchall()
        live.update(row["id"] for row in rows)
    return frozenset(live)


def _fact_is_live(store: FactStore, fact_id: str) -> bool:
    return bool(live_subset(store, (fact_id,)))


# ---------------------------------------------------------------------- rebuilds


def rebuild(
    store: FactStore,
    view: View,
    *,
    inducers: Mapping[ViewKind, Inducer],
    now: str | None = None,
) -> View | None:
    """Rerun the view's own induction and store the result (§7 allows this at any time).

    Returns ``None`` when the induction now produces nothing: a view that no longer
    describes anything is retired rather than kept at its old evidence.
    """
    inducer = inducers.get(view.kind)
    if inducer is None:
        raise SchemaError(f"no inducer registered for {view.kind}")
    evidence = tuple(inducer(store, view.derivation))
    if not evidence:
        retire(store, view.view_id)
        return None
    updated = new_view(
        view.kind,
        claim=view.claim,
        evidence_facts=evidence,
        view_id=view.view_id,
        project_id=view.project_id,
        status=view.status,
        maturity=view.maturity,
        counter_facts=view.counter_facts,
        attribution=view.attribution,
        occurrences=len(evidence),
        coverage_start=view.coverage_start,
        version=view.version + 1,
        derivation=view.derivation,
    )
    save(store, updated)
    return updated


def evidence_coverage(
    store: FactStore, *, inducers: Mapping[ViewKind, Inducer] | None = None
) -> dict[str, object]:
    """§12's P4 gate: every lesson and playbook view must have its evidence bound.

    Reported per kind rather than as one number, because "100% coverage" over a table with
    no lesson views in it is a tautology, and that is exactly the reading a single
    percentage invites.
    """
    by_kind_counts: dict[str, dict[str, int]] = {}
    missing: list[str] = []
    for view in all_views(store):
        if view.status in DEAD_STATUSES:
            continue
        bucket = by_kind_counts.setdefault(
            str(view.kind), {"views": 0, "with_evidence": 0, "live_evidence": 0}
        )
        bucket["views"] += 1
        if view.evidence_facts:
            bucket["with_evidence"] += 1
        unresolved = [f for f in view.evidence_facts if not _fact_is_live(store, f)]
        if view.evidence_facts and not unresolved:
            bucket["live_evidence"] += 1
        else:
            missing.append(view.view_id)
    total = sum(bucket["views"] for bucket in by_kind_counts.values())
    covered = sum(bucket["live_evidence"] for bucket in by_kind_counts.values())
    return {
        "views": total,
        "covered": covered,
        "coverage": (covered / total) if total else 1.0,
        "by_kind": by_kind_counts,
        "uncovered": missing,
        "inducers_supplied": inducers is not None,
    }


# --------------------------------------------------------------------- internals


def _row_to_view(row) -> View:
    return View(
        view_id=row["id"],
        kind=ViewKind(row["kind"]),
        claim=row["claim"],
        evidence_facts=tuple(json.loads(row["evidence_facts"])),
        project_id=row["project_id"],
        status=ViewStatus(row["status"]),
        maturity=row["maturity"],
        counter_facts=tuple(json.loads(row["counter_facts"])),
        attribution=Attribution(row["attribution"]),
        occurrences=row["occurrences"],
        coverage_start=row["coverage_start"],
        coverage_end=row["coverage_end"],
        consolidated_at=row["consolidated_at"] or "",
        version=row["version"],
        derivation=json.loads(row["derivation"] or "{}"),
    )
