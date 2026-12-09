"""Fact state machine (design G4).

Three independent axes, and every transition is guarded. The point of putting this
in one module is that "what states exist" and "how may they change" must have a
single answer that tests can pin down; the database only stores the result.
"""

from __future__ import annotations

from dataclasses import dataclass

from ams.errors import SchemaError
from ams.models.fact import Fact, Lifecycle, Validity, Visibility

# ----------------------------------------------------------------- lifecycle

_LIFECYCLE_ALLOWED: dict[Lifecycle, frozenset[Lifecycle]] = {
    Lifecycle.CANDIDATE: frozenset({Lifecycle.ACTIVE, Lifecycle.RETIRED}),
    Lifecycle.ACTIVE: frozenset({Lifecycle.RETIRED}),
    Lifecycle.RETIRED: frozenset(),
}

# ------------------------------------------------------------------ validity

_VALIDITY_ALLOWED: dict[Validity, frozenset[Validity]] = {
    Validity.VALID: frozenset({Validity.SUPERSEDED, Validity.INVALIDATED}),
    # A superseded fact can be restored by rollback of the change set that
    # superseded it; an invalidated one only by an operator-confirmed rebuild.
    Validity.SUPERSEDED: frozenset({Validity.VALID, Validity.INVALIDATED}),
    Validity.INVALIDATED: frozenset({Validity.VALID}),
}

# ---------------------------------------------------------------- visibility

_VISIBILITY_ALLOWED: dict[Visibility, frozenset[Visibility]] = {
    # Nothing leaves the tombstone: a tombstone is an audit anchor, and resurrecting
    # content after a governance deletion is a new fact, not a state change.
    Visibility.NORMAL: frozenset({Visibility.RESTRICTED, Visibility.TOMBSTONED}),
    # A restriction *is* reversible, and §11 requires it: 遗忘机制 lists TTL alongside
    # sensitive deletion, and a TTL that cannot end is not a TTL. The two are asymmetric on
    # purpose — `restrict` is a decision about *access* to content that still exists, while
    # `tombstone` is a decision about the content itself.
    Visibility.RESTRICTED: frozenset({Visibility.NORMAL, Visibility.TOMBSTONED}),
    Visibility.TOMBSTONED: frozenset(),
}


def _check(axis: str, allowed: dict, current, target) -> None:
    if current == target:
        return
    if target not in allowed[current]:
        raise SchemaError(f"illegal {axis} transition: {current} -> {target}")


@dataclass(frozen=True, slots=True)
class Transition:
    """A requested state change, applied all-or-nothing."""

    lifecycle: Lifecycle | None = None
    validity: Validity | None = None
    visibility: Visibility | None = None

    def apply(self, fact: Fact) -> Fact:
        lifecycle = self.lifecycle or fact.lifecycle
        validity = self.validity or fact.validity
        visibility = self.visibility or fact.visibility

        _check("lifecycle", _LIFECYCLE_ALLOWED, fact.lifecycle, lifecycle)
        _check("validity", _VALIDITY_ALLOWED, fact.validity, validity)
        _check("visibility", _VISIBILITY_ALLOWED, fact.visibility, visibility)

        # Cross-axis rules. A tombstoned fact may be retired but must stay
        # geometry-visible; anything not active cannot carry a fresh valid assertion.
        if visibility is Visibility.TOMBSTONED and lifecycle is Lifecycle.CANDIDATE:
            raise SchemaError("a tombstoned fact cannot remain a candidate")
        if lifecycle is Lifecycle.RETIRED and validity is Validity.VALID and (
            visibility is Visibility.NORMAL
        ):
            raise SchemaError(
                "retired + valid + normal has no meaning: retire with a validity "
                "or visibility reason"
            )

        fact.lifecycle = lifecycle
        fact.validity = validity
        fact.visibility = visibility
        return fact


# -------------------------------------------------------------- named events


def activate(fact: Fact) -> Fact:
    """Candidate -> active, the only way into default retrieval."""
    if not fact.has_provenance:
        # Invariant 5: no provenance, no active memory.
        raise SchemaError(f"fact {fact.fact_id} has no provenance and cannot be activated")
    return Transition(lifecycle=Lifecycle.ACTIVE).apply(fact)


def supersede(fact: Fact, *, superseded_by: str) -> Fact:
    """Validity -> superseded, via a correction block or an explicit replacement."""
    if superseded_by == fact.fact_id:
        raise SchemaError("a fact cannot supersede itself")
    return Transition(validity=Validity.SUPERSEDED).apply(fact)


def invalidate(fact: Fact) -> Fact:
    """Validity -> invalidated.

    Reached when the source block hash no longer matches, i.e. the source was edited
    in place. Design G5: invalidation is automatic, rebuilding is not — the fact
    stays invalidated until an operator confirms a rebuild.
    """
    return Transition(validity=Validity.INVALIDATED).apply(fact)


def tombstone(fact: Fact) -> Fact:
    """Visibility -> tombstoned, the end of the line for content."""
    return Transition(visibility=Visibility.TOMBSTONED).apply(fact)


def restrict(fact: Fact) -> Fact:
    """Visibility -> restricted: content withheld, existence still auditable."""
    return Transition(visibility=Visibility.RESTRICTED).apply(fact)


def unrestrict(fact: Fact) -> Fact:
    """Visibility restricted -> normal: a restriction lifted (§11 TTL, project reopened).

    The inverse of ``restrict`` and the counterpart of rollback on the validity axis. Only
    reachable from ``restricted``: a tombstone stays terminal, because lifting a deletion is
    a new fact with new provenance, not a state change on an old one.
    """
    if fact.visibility is not Visibility.RESTRICTED:
        raise SchemaError(
            f"fact {fact.fact_id} is {fact.visibility}, not restricted: only a restriction"
            " can be lifted"
        )
    return Transition(visibility=Visibility.NORMAL).apply(fact)


def restore_superseded(fact: Fact) -> Fact:
    """Rollback of a change set. Only valid from ``superseded``."""
    return Transition(validity=Validity.VALID).apply(fact)


def is_retrievable(fact: Fact, now: str) -> bool:
    """Primary-evidence retrievability: the fact may answer the question."""
    return fact.is_active(now)


def is_surfaced_as_history(fact: Fact, now: str) -> bool:
    """History/conflict hint retrievability: the fact may be shown, not relied on."""
    if fact.visibility is Visibility.TOMBSTONED:
        return True
    if fact.visibility is not Visibility.NORMAL:
        return False
    if fact.lifecycle is not Lifecycle.ACTIVE:
        return False
    return fact.validity is Validity.SUPERSEDED or fact.is_expired(now)