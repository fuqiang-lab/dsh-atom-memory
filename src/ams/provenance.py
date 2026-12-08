"""Provenance verification and the four-way source-change triage (design G5).

The rule this module implements is asymmetric on purpose: **invalidation is automatic,
rebuilding is not.** A hash mismatch means invariant 1 (append-only) was violated,
which is a governance event. Auto-rebuilding would silently absorb the violation and
make "the source is immutable" decorative.

Every source change lands in exactly one of four classes, and each class has one
action. Keeping them in one function is what stops the two contradictory behaviours
in the original design (mark vs rebuild) from reappearing:

    append        -> extract the new blocks
    correction    -> supersede the cited facts, link the new ones
    in_place_edit -> invalidate the cited facts, queue for an operator
    deleted       -> tombstone, keep the audit trail

The metrics are computed from the same classifier, so "evidence mismatch rate" and
"provenance coverage" cannot disagree about what happened.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum

from ams.blocks import Block
from ams.lifecycle import invalidate, supersede, tombstone
from ams.models.fact import Fact, Lifecycle, Validity, Visibility
from ams.store import FactStore, now_iso

logger = logging.getLogger(__name__)


def superseded(fact: Fact) -> Fact:
    """Validity -> superseded, used when a correction block replaces the source.

    Wraps ``lifecycle.supersede`` because that function takes the replacing fact id;
    triage only needs the axis change, and the ``supersedes`` edge is written when the
    correction block itself is extracted.
    """
    from ams.lifecycle import Transition

    return Transition(validity=Validity.SUPERSEDED).apply(fact)


class SourceChange(StrEnum):
    UNCHANGED = "unchanged"
    APPEND = "append"
    CORRECTION = "correction"
    IN_PLACE_EDIT = "in_place_edit"
    DELETED = "deleted"


@dataclass(frozen=True, slots=True)
class BlockState:
    """What the current source file says about one block id."""

    block_id: str
    block_hash: str


@dataclass
class TriageReport:
    """Outcome of reconciling the fact table against the current source."""

    action: SourceChange
    affected_facts: list[str] = field(default_factory=list)
    invalidated: list[str] = field(default_factory=list)
    superseded: list[str] = field(default_factory=list)
    tombstoned: list[str] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)
    reasons: dict[str, int] = field(default_factory=dict)

    def note(self, reason: str) -> None:
        self.reasons[reason] = self.reasons.get(reason, 0) + 1


def verify_fact(store: FactStore, fact_id: str, current: dict[str, BlockState]) -> bool:
    """Whether every source of a fact still resolves to a matching block."""
    sources = store.sources(fact_id)
    if not sources:
        return False
    for source in sources:
        state = current.get(source.block_id)
        if state is None or state.block_hash != source.block_hash:
            return False
    return True


def reconcile_block(
    store: FactStore,
    *,
    block_id: str,
    current_hash: str | None,
    replaced_by: str | None = None,
) -> TriageReport:
    """Reconcile the facts citing one block against its present state.

    ``current_hash`` is ``None`` when the block no longer exists in the source.
    ``replaced_by`` is the id of a correction block, when one was found.
    """
    facts = store.by_block(block_id)

    if current_hash is None:
        report = TriageReport(action=SourceChange.DELETED)
        for fact in facts:
            report.affected_facts.append(fact.fact_id)
            if fact.visibility is Visibility.TOMBSTONED:
                report.note("already_tombstoned")
                continue
            _apply(store, tombstone(fact))
            report.tombstoned.append(fact.fact_id)
        return report

    if not facts:
        return TriageReport(action=SourceChange.APPEND)

    mismatched = [fact for fact in facts if not _hash_matches(store, fact, block_id, current_hash)]
    if not mismatched:
        return TriageReport(action=SourceChange.UNCHANGED)

    if replaced_by is not None:
        report = TriageReport(action=SourceChange.CORRECTION)
        for fact in mismatched:
            report.affected_facts.append(fact.fact_id)
            if fact.validity is not Validity.VALID:
                report.note("already_not_valid")
                continue
            _apply(store, superseded(fact))
            report.superseded.append(fact.fact_id)
        return report

    report = TriageReport(action=SourceChange.IN_PLACE_EDIT)
    for fact in mismatched:
        report.affected_facts.append(fact.fact_id)
        if fact.validity is Validity.INVALIDATED:
            report.note("already_invalidated")
            continue
        try:
            _apply(store, invalidate(fact))
            report.invalidated.append(fact.fact_id)
        except Exception as exc:
            # Invalidation must never delete an edge or drop a fact: a stuck fact is
            # escalated, not cleaned up (design §9).
            logger.error("failed to invalidate %s: %s", fact.fact_id, exc)
            report.note("invalidate_failed")
    return report


def reconcile_session(
    store: FactStore,
    *,
    blocks: Iterable[Block],
    previous_hashes: dict[str, str],
) -> list[TriageReport]:
    """Reconcile every block of one session against its previous hash map."""
    current = {block.block_id: block.block_hash for block in blocks}
    corrections = {
        block.correction_of: block.block_id for block in blocks if block.correction_of
    }
    reports: list[TriageReport] = []

    for block in blocks:
        previous = previous_hashes.get(block.block_id)
        if previous is None:
            reports.append(TriageReport(action=SourceChange.APPEND))
            continue
        if previous == block.block_hash:
            reports.append(TriageReport(action=SourceChange.UNCHANGED))
            continue
        reports.append(
            reconcile_block(
                store,
                block_id=block.block_id,
                current_hash=block.block_hash,
                replaced_by=corrections.get(block.block_id),
            )
        )

    for block_id in previous_hashes.keys() - current.keys():
        reports.append(reconcile_block(store, block_id=block_id, current_hash=None))

    return reports


def provenance_metrics(store: FactStore, current: dict[str, BlockState]) -> dict[str, float]:
    """The two metrics that must never be conflated.

    ``provenance_coverage`` — share of active, normal facts whose evidence resolves.
    ``evidence_mismatch_rate`` — share of facts whose evidence does not resolve. An
    invalidated fact leaves the coverage denominator, so a source violation raises the
    mismatch rate instead of silently lowering coverage.
    """
    rows = store.db.connection.execute(
        "SELECT id, validity, visibility, lifecycle FROM facts"
    ).fetchall()
    active_normal = [
        row
        for row in rows
        if row["lifecycle"] == Lifecycle.ACTIVE
        and row["visibility"] == Visibility.NORMAL
        and row["validity"] == Validity.VALID
    ]
    if not rows:
        return {"provenance_coverage": 1.0, "evidence_mismatch_rate": 0.0}

    covered = sum(1 for row in active_normal if verify_fact(store, row["id"], current))
    mismatched = sum(1 for row in rows if not verify_fact(store, row["id"], current))
    return {
        "provenance_coverage": covered / len(active_normal) if active_normal else 1.0,
        "evidence_mismatch_rate": mismatched / len(rows),
    }


# --------------------------------------------------------------- internals


def _hash_matches(store: FactStore, fact: Fact, block_id: str, current_hash: str) -> bool:
    for source in store.sources(fact.fact_id):
        if source.block_id == block_id:
            return source.block_hash == current_hash
    return False


def _apply(store: FactStore, updated: Fact) -> None:
    """Persist one state transition.

    Takes the already-mutated Fact rather than a callable: ``ams.lifecycle`` already
    raises on an illegal transition, so by the time this runs the change is decided
    and this function only has to make it durable.
    """
    with store.db.transaction() as connection:
        connection.execute(
            "UPDATE facts SET lifecycle = ?, validity = ?, visibility = ? WHERE id = ?",
            (
                str(updated.lifecycle),
                str(updated.validity),
                str(updated.visibility),
                updated.fact_id,
            ),
        )


def queue_operator_review(store: FactStore, *, fact_ids: Iterable[str], reason: str) -> None:
    """Record that a rebuild or a decision is waiting on a human.

    G5 has no automatic rebuild path, so the queue entry is the only thing that turns
    an invalidated fact back into a usable one. It is written to ``rebuild_log`` with
    ``trigger='operator_confirm'`` and ``finished_at`` NULL until resolved.
    """
    import uuid

    ids = list(fact_ids)
    if not ids:
        return
    with store.db.transaction() as connection:
        connection.execute(
            "INSERT INTO rebuild_log (id, trigger, scope, level, reason, started_at,"
            " finished_at, result) VALUES (?,?,?,?,?,?,NULL,?)",
            (
                f"r_{uuid.uuid4().hex[:16]}",
                "operator_confirm",
                ",".join(ids),
                2,
                reason,
                now_iso(),
                "pending",
            ),
        )