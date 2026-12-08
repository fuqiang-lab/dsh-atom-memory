"""Atomic facts and their provenance.

Three state axes, deliberately independent (design G4):

    lifecycle   candidate -> active -> retired   (does the fact exist in the store)
    validity    valid | superseded | invalidated  (is the assertion still true)
    visibility  normal | restricted | tombstoned  (may the content be shown)

Contradiction is *not* a state. It only exists between two facts, so it is a
derived ``contradicts`` relation with a resolution field. Expiry is *not* a stored
state either: it is ``valid_to < now``, computed at query time, so no background
job has to sweep the table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Lifecycle(StrEnum):
    CANDIDATE = "candidate"
    ACTIVE = "active"
    RETIRED = "retired"


class Validity(StrEnum):
    VALID = "valid"
    SUPERSEDED = "superseded"
    INVALIDATED = "invalidated"


class Visibility(StrEnum):
    NORMAL = "normal"
    RESTRICTED = "restricted"
    TOMBSTONED = "tombstoned"


class AttributedTo(StrEnum):
    """Who asserted the fact. Part of the dedup key: an agent inference must never
    merge into a user assertion."""

    USER = "user"
    AGENT = "agent"
    SYSTEM = "system"
    EXTERNAL = "external"


class FactType(StrEnum):
    PROGRESS = "progress"
    PLAN = "plan"
    BLOCKER = "blocker"
    DECISION = "decision"
    RISK = "risk"
    CANCELLED = "cancelled"
    DISCUSSION = "discussion"


@dataclass(frozen=True, slots=True)
class FactSource:
    """One piece of evidence for a fact: a character range inside one block.

    A fact may cite several sources and cross blocks; the unit of evidence is
    (block, char range), not the block itself.
    """

    file_path: str
    block_id: str
    block_hash: str
    char_start: int
    char_end: int
    context_window: int = 0

    def __post_init__(self) -> None:
        if not self.file_path or not self.block_id:
            raise ValueError("fact source needs file_path and block_id")
        if self.char_start < 0 or self.char_end < self.char_start:
            raise ValueError(f"invalid char range {self.char_start}:{self.char_end}")


@dataclass(slots=True)
class Fact:
    """A single evidenced assertion."""

    fact_id: str
    statement: str
    fact_type: FactType
    project_id: str
    attributed_to: AttributedTo
    sources: tuple[FactSource, ...]

    subject_norm: str = ""
    predicate_norm: str = ""
    object_norm: str = ""
    related_projects: tuple[str, ...] = ()
    valid_from: str | None = None
    valid_to: str | None = None
    observed_at: str | None = None
    recorded_at: str | None = None
    lifecycle: Lifecycle = Lifecycle.CANDIDATE
    validity: Validity = Validity.VALID
    visibility: Visibility = Visibility.NORMAL
    confidence: float = 0.0
    extractor_version: str = ""
    batch_id: str = ""
    entity_anchors: tuple[str, ...] = ()
    sensitive: bool = False
    dedup_key: str = ""
    text_hash: str = ""
    extra: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.fact_id:
            raise ValueError("fact_id is required")
        if not self.statement.strip():
            raise ValueError("statement must not be empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence out of range: {self.confidence}")
        # No check that valid_to >= valid_from. An expired fact is the normal end state
        # of a valid one, so "valid_to is in the past" is not corruption — rejecting it
        # here would make reading an expired fact raise, which turns a routine query
        # into a crash. Ordering is enforced on the *write* path instead, where it is a
        # real mistake rather than an expected state.

    @property
    def has_provenance(self) -> bool:
        return bool(self.sources)

    def is_expired(self, now: str) -> bool:
        """Expiry is derived, never stored."""
        return bool(self.valid_to) and self.valid_to <= now

    def is_active(self, now: str) -> bool:
        """Whether the fact may be recalled as primary evidence."""
        return (
            self.lifecycle is Lifecycle.ACTIVE
            and self.validity is Validity.VALID
            and self.visibility is Visibility.NORMAL
            and not self.is_expired(now)
        )

    def may_be_surfaced(self) -> bool:
        """Whether the fact may be surfaced at all, e.g. as a tombstone notice."""
        return self.lifecycle is not Lifecycle.RETIRED or self.visibility is Visibility.TOMBSTONED