"""Fact persistence: writes, dedup merge and contradiction detection (G4/G6).

This module owns the three rules that make the fact table trustworthy:

* **Write** — a fact cannot be stored without provenance, and its dedup key is
  computed here from the slots, never accepted from the caller.
* **Merge** — a slot collision folds the new evidence into the existing fact instead
  of creating a second row, but ``attributed_to`` is part of the key, so an agent
  inference never folds into a user assertion.
* **Contradict** — the same slot with a different object is *not* a duplicate. It
  produces a ``contradicts`` edge with no resolution; resolution is an operator act.

Every write path runs inside one transaction so a half-applied change set (fact
stored, provenance missing) is impossible.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from ams.dedup import SlotKey, normalize_text_hash
from ams.errors import DuplicateFactError, ProvenanceError, SchemaError
from ams.lifecycle import activate, supersede
from ams.models.fact import (
    AttributedTo,
    Fact,
    FactSource,
    FactType,
    Lifecycle,
    Validity,
    Visibility,
)
from ams.storage.db import Database


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_fact_id() -> str:
    return f"f_{uuid.uuid4().hex[:16]}"


@dataclass(frozen=True, slots=True)
class WriteResult:
    """What happened to one attempted write.

    ``status`` is one of ``inserted`` / ``merged`` / ``collided_contradiction`` /
    ``duplicate``; callers switch on it rather than on row counts.
    """

    fact: Fact
    status: str
    contradiction_with: tuple[str, ...] = ()

    @property
    def is_new(self) -> bool:
        return self.status == "inserted"


class FactStore:
    """Read/write layer for atomic facts."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------ write

    def add(self, fact: Fact, *, recorded_at: str | None = None) -> WriteResult:
        """Persist a fact, deduping on the semantic slot key.

        A caller-supplied ``dedup_key`` is ignored: identity is derived from the slots
        here so that two code paths cannot disagree about what "the same fact" means.

        Lookup and insert use the *same* key — the fingerprint — rather than two
        different predicates over the same columns. An earlier version re-derived the
        match with SQL over ``subject_norm``/``valid_from_day``/..., which disagreed with
        the unique index at the edges of normalisation and produced
        ``DuplicateFactError`` instead of a merge.
        """
        if not fact.sources:
            raise ProvenanceError(f"fact {fact.fact_id} has no source refs")
        if fact.valid_from and fact.valid_to and fact.valid_to < fact.valid_from:
            # Enforced here, not in the model: an expired fact is a normal end state and
            # must stay readable. A malformed window is only a mistake at write time.
            raise SchemaError(
                f"fact {fact.fact_id} has valid_to {fact.valid_to} before valid_from {fact.valid_from}"
            )

        key = SlotKey.build(
            project_id=fact.project_id,
            subject_norm=fact.subject_norm,
            predicate_norm=fact.predicate_norm,
            object_norm=fact.object_norm,
            valid_from=fact.valid_from,
            attributed_to=fact.attributed_to,
        )
        dedup_key = key.fingerprint()
        if key.is_slotless:
            # A slotless fact's fingerprint is the hash of empty slots, so every such
            # fact shares it. Mixing the text hash in keeps the unique index meaningful:
            # a repeated sentence still dedupes, two different ones do not collide.
            dedup_key = f"slotless:{normalize_text_hash(fact.statement)}"
        text_hash = normalize_text_hash(fact.statement)
        recorded = recorded_at or fact.recorded_at or now_iso()

        with self.db.transaction() as connection:
            existing = self._find_by_key(connection, fact.project_id, dedup_key, fact, key)
            if existing is not None:
                merged, status = self._merge(connection, existing, fact, text_hash)
                return WriteResult(fact=merged, status=status)

            collided = self._find_conflicting(connection, fact, key)
            fact.dedup_key = dedup_key
            fact.text_hash = text_hash
            fact.recorded_at = recorded
            if fact.lifecycle is Lifecycle.CANDIDATE and fact.sources:
                # Storage always lands activated: a candidate exists only inside the
                # extraction pipeline, and holding candidates in the table would make
                # every query carry a state filter for a row nobody can use yet.
                activate(fact)
            self._insert(connection, fact)
            self._insert_sources(connection, fact)

        if collided:
            self._record_contradictions(fact, collided)
            return WriteResult(
                fact=fact,
                status="collided_contradiction",
                contradiction_with=tuple(collided),
            )
        return WriteResult(fact=fact, status="inserted")

    def add_many(self, facts: Iterable[Fact]) -> list[WriteResult]:
        """Write facts in order, each in its own transaction.

        Deliberately not one big transaction: a single bad fact must not roll back the
        rest of a batch, and the per-fact boundary is what the change-set model expects.
        """
        return [self.add(fact) for fact in facts]

    # ------------------------------------------------------------------- read

    def get(self, fact_id: str) -> Fact | None:
        row = self.db.connection.execute(
            "SELECT * FROM facts WHERE id = ?", (fact_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_fact(row)

    def sources(self, fact_id: str) -> tuple[FactSource, ...]:
        rows = self.db.connection.execute(
            "SELECT file_path, block_id, block_hash, char_start, char_end, context_window"
            " FROM fact_sources WHERE fact_id = ? ORDER BY seq",
            (fact_id,),
        ).fetchall()
        return tuple(
            FactSource(
                file_path=row["file_path"],
                block_id=row["block_id"],
                block_hash=row["block_hash"],
                char_start=row["char_start"],
                char_end=row["char_end"],
                context_window=row["context_window"],
            )
            for row in rows
        )

    def by_block(self, block_id: str) -> list[Fact]:
        """Facts whose evidence lives in one block.

        This is the exact set an in-place edit to that block must invalidate (G5).
        """
        rows = self.db.connection.execute(
            "SELECT DISTINCT f.* FROM facts f"
            " JOIN fact_sources s ON s.fact_id = f.id"
            " WHERE s.block_id = ? ORDER BY f.recorded_at",
            (block_id,),
        ).fetchall()
        return [self._row_to_fact(row) for row in rows]

    def count(self, *, project_id: str | None = None) -> int:
        if project_id is None:
            row = self.db.connection.execute("SELECT COUNT(*) FROM facts").fetchone()
        else:
            row = self.db.connection.execute(
                "SELECT COUNT(*) FROM facts WHERE project_id = ?", (project_id,)
            ).fetchone()
        return int(row[0])

    # --------------------------------------------------------------- internals

    def _find_by_key(
    self, connection, project_id: str, dedup_key: str, fact: Fact, key: SlotKey
) -> Fact | None:
        """Find the row this fact would collide with on the unique index.

        The key is the single source of truth for identity, so this queries it directly
        instead of re-deriving the match from column predicates — two derivations of the
        same identity are two chances to disagree.

        A slotless fact hashes its empty slots, so every slotless fact on the same day
        would collide on one fingerprint. That is wrong: "no slots" means "we do not
        know what this is about", not "these are all the same claim". Such facts fall
        back to (project, text_hash, attribution, day) so a repeated slotless sentence
        still dedupes without swallowing unrelated ones.
        """
        if key.is_slotless:
            row = connection.execute(
                "SELECT * FROM facts WHERE project_id = ? AND text_hash = ?"
                " AND attributed_to = ?"
                " AND substr(COALESCE(valid_from, ''), 1, 10) = ?"
                " AND validity != 'invalidated' LIMIT 1",
                (
                    project_id,
                    normalize_text_hash(fact.statement),
                    str(fact.attributed_to),
                    key.valid_from_day,
                ),
            ).fetchone()
        else:
            row = connection.execute(
                "SELECT * FROM facts WHERE project_id = ? AND dedup_key = ?"
                " AND validity != 'invalidated' LIMIT 1",
                (project_id, dedup_key),
            ).fetchone()
        return self._row_to_fact(row) if row is not None else None

    def _find_conflicting(self, connection, fact: Fact, key: SlotKey) -> list[str]:
        """Facts on the same slot with a different object: candidate contradictions."""
        if key.is_slotless or not key.object:
            # Without an object there is nothing to disagree about; treating an empty
            # object as a conflicting value would flag every partial extraction.
            return []
        rows = connection.execute(
            "SELECT id FROM facts WHERE project_id = ? AND subject_norm = ?"
            " AND predicate_norm = ? AND object_norm != '' AND object_norm != ?"
            " AND substr(COALESCE(valid_from, ''), 1, 10) = ?"
            " AND attributed_to = ? AND lifecycle = 'active'"
            " AND validity = 'valid' AND visibility = 'normal'",
            (
                fact.project_id,
                key.subject,
                key.predicate,
                key.object,
                key.valid_from_day,
                str(key.attributed_to),
            ),
        ).fetchall()
        return [row["id"] for row in rows]

    def _merge(
        self, connection, existing: Fact, incoming: Fact, text_hash: str
    ) -> tuple[Fact, str]:
        """Fold new evidence into an existing fact.

        The existing statement wins: rewriting it would change what an already-cited
        fact says, and every downstream view cites facts by id. Only evidence and
        confidence move.
        """
        existing_sources = {(s.block_id, s.char_start, s.char_end) for s in self.sources(existing.fact_id)}
        start = len(existing_sources)
        new_sources = [
            source
            for source in incoming.sources
            if (source.block_id, source.char_start, source.char_end) not in existing_sources
        ]
        for offset, source in enumerate(new_sources):
            connection.execute(
                "INSERT OR IGNORE INTO fact_sources"
                " (fact_id, seq, file_path, block_id, block_hash, char_start, char_end, context_window)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (
                    existing.fact_id,
                    start + offset,
                    source.file_path,
                    source.block_id,
                    source.block_hash,
                    source.char_start,
                    source.char_end,
                    source.context_window,
                ),
            )
        if incoming.confidence > existing.confidence:
            connection.execute(
                "UPDATE facts SET confidence = ? WHERE id = ?",
                (incoming.confidence, existing.fact_id),
            )
            existing.confidence = incoming.confidence
        return existing, ("merged" if new_sources else "duplicate")

    def _insert(self, connection, fact: Fact) -> None:
        try:
            connection.execute(
                "INSERT INTO facts (id, statement, fact_type, project_id, related_projects,"
                " subject_norm, predicate_norm, object_norm, valid_from, valid_to,"
                " observed_at, recorded_at, lifecycle, validity, visibility, attributed_to,"
                " confidence, extractor_version, batch_id, entity_anchors, sensitive,"
                " dedup_key, text_hash)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    fact.fact_id,
                    fact.statement,
                    str(fact.fact_type),
                    fact.project_id,
                    json.dumps(list(fact.related_projects), ensure_ascii=False),
                    fact.subject_norm,
                    fact.predicate_norm,
                    fact.object_norm,
                    fact.valid_from,
                    fact.valid_to,
                    fact.observed_at,
                    fact.recorded_at,
                    str(fact.lifecycle),
                    str(fact.validity),
                    str(fact.visibility),
                    str(fact.attributed_to),
                    fact.confidence,
                    fact.extractor_version,
                    fact.batch_id,
                    json.dumps(list(fact.entity_anchors), ensure_ascii=False),
                    1 if fact.sensitive else 0,
                    fact.dedup_key,
                    fact.text_hash,
                ),
            )
        except Exception as exc:
            message = str(exc)
            if "UNIQUE" in message:
                raise DuplicateFactError(
                    f"fact {fact.fact_id} collides on dedup key {fact.dedup_key}"
                ) from exc
            raise

    def _insert_sources(self, connection, fact: Fact) -> None:
        for seq, source in enumerate(fact.sources):
            connection.execute(
                "INSERT INTO fact_sources"
                " (fact_id, seq, file_path, block_id, block_hash, char_start, char_end, context_window)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (
                    fact.fact_id,
                    seq,
                    source.file_path,
                    source.block_id,
                    source.block_hash,
                    source.char_start,
                    source.char_end,
                    source.context_window,
                ),
            )

    def _record_contradictions(self, fact: Fact, others: Sequence[str]) -> None:
        """Create unresolved ``contradicts`` edges.

        ``resolution`` stays NULL on purpose: design invariant 5 says contradictions are
        surfaced and co-presented, never silently arbitrated.

        ``evidence_ref`` cites the *new* fact's block, because that block is what makes
        the contradiction observable: it is the block that asserts a different object for
        the same slot. Leaving it NULL made every contradiction edge unciteable, which is
        the one edge type a reader most needs to check by hand.
        """
        evidence_ref = fact.sources[0].block_id if fact.sources else None
        with self.db.transaction() as connection:
            for other_id in others:
                connection.execute(
                    "INSERT OR IGNORE INTO edges"
                    " (id, src_fact, dst_fact, etype, confidence, project_id, state,"
                    "  resolution, created_by, evidence_ref, created_at)"
                    " VALUES (?,?,?,'contradicts',?,?,'active',NULL,'extractor',?,?)",
                    (
                        f"e_{uuid.uuid4().hex[:16]}",
                        fact.fact_id,
                        other_id,
                        0.5,
                        fact.project_id,
                        evidence_ref,
                        now_iso(),
                    ),
                )

    def _row_to_fact(self, row) -> Fact:
        """Materialise a fact, including its provenance.

        ``sources`` used to be hardcoded to ``()`` here, on the reasoning that
        provenance is fetched separately. That silently stripped evidence from every
        fact that came back from the database, so anything reading a fact — edge
        generation, packing, repair — saw a fact with no evidence, and invariant 5
        ("no fact without provenance enters active memory") held only for facts that
        had just been written in-process.
        """
        fact_id = row["id"]
        return Fact(
            fact_id=fact_id,
            statement=row["statement"],
            fact_type=FactType(row["fact_type"]),
            project_id=row["project_id"],
            attributed_to=AttributedTo(row["attributed_to"]),
            sources=self.sources(fact_id),
            subject_norm=row["subject_norm"],
            predicate_norm=row["predicate_norm"],
            object_norm=row["object_norm"],
            related_projects=tuple(json.loads(row["related_projects"])),
            valid_from=row["valid_from"],
            valid_to=row["valid_to"],
            observed_at=row["observed_at"],
            recorded_at=row["recorded_at"],
            lifecycle=Lifecycle(row["lifecycle"]),
            validity=Validity(row["validity"]),
            visibility=Visibility(row["visibility"]),
            confidence=row["confidence"],
            extractor_version=row["extractor_version"],
            batch_id=row["batch_id"],
            entity_anchors=tuple(json.loads(row["entity_anchors"])),
            sensitive=bool(row["sensitive"]),
            dedup_key=row["dedup_key"],
            text_hash=row["text_hash"],
        )


def build_fact(
    *,
    statement: str,
    sources: Sequence[FactSource],
    project_id: str,
    fact_type: FactType = FactType.DISCUSSION,
    attributed_to: AttributedTo = AttributedTo.AGENT,
    subject: str = "",
    predicate: str = "",
    object_: str = "",
    valid_from: str | None = None,
    valid_to: str | None = None,
    confidence: float = 0.5,
    extractor_version: str = "",
    entity_anchors: Sequence[str] = (),
    related_projects: Sequence[str] = (),
    fact_id: str | None = None,
) -> Fact:
    """Assemble a fact with a fresh id.

    Kept out of ``Fact.__init__`` so the model stays a plain data type and id
    generation stays testable in isolation.
    """
    return Fact(
        fact_id=fact_id or new_fact_id(),
        statement=statement,
        fact_type=fact_type,
        project_id=project_id,
        attributed_to=attributed_to,
        sources=tuple(sources),
        subject_norm=subject,
        predicate_norm=predicate,
        object_norm=object_,
        valid_from=valid_from,
        valid_to=valid_to,
        observed_at=valid_from,
        confidence=confidence,
        extractor_version=extractor_version,
        entity_anchors=tuple(entity_anchors),
        related_projects=tuple(related_projects),
    )


def record_edge(
    store: FactStore,
    *,
    src_fact: str,
    dst_fact: str,
    etype: str,
    confidence: float = 0.5,
    created_by: str = "extractor",
    evidence_ref: str | None = None,
) -> str:
    """Insert one typed edge, idempotently.

    Used by supersede and by the extraction pipeline; kept here so every edge writer
    goes through the same column list and the same active-pair uniqueness.
    """
    row = store.db.connection.execute(
        "SELECT project_id FROM facts WHERE id = ?", (src_fact,)
    ).fetchone()
    project_id = row["project_id"] if row else ""
    edge_id = f"e_{uuid.uuid4().hex[:16]}"
    with store.db.transaction() as connection:
        connection.execute(
            "INSERT OR IGNORE INTO edges"
            " (id, src_fact, dst_fact, etype, confidence, project_id, state,"
            "  resolution, created_by, evidence_ref, created_at)"
            " VALUES (?,?,?,?,?,?,'active',NULL,?,?,?)",
            (
                edge_id,
                src_fact,
                dst_fact,
                etype,
                confidence,
                project_id,
                created_by,
                evidence_ref,
                now_iso(),
            ),
        )
    return edge_id


def supersede_fact(store: FactStore, old_id: str, new_id: str) -> None:
    """Mark ``old_id`` superseded by ``new_id`` and add the edge, atomically."""
    with store.db.transaction() as connection:
        row = connection.execute("SELECT * FROM facts WHERE id = ?", (old_id,)).fetchone()
        if row is None:
            raise ProvenanceError(f"cannot supersede unknown fact {old_id}")
        if store.get(new_id) is None:
            raise ProvenanceError(f"cannot supersede with unknown fact {new_id}")
        fact = store._row_to_fact(row)
        supersede(fact, superseded_by=new_id)
        connection.execute(
            "UPDATE facts SET validity = ? WHERE id = ?", (str(fact.validity), old_id)
        )
        # Cite the block that does the superseding, same rule as ``contradicts``: the
        # edge must point at the evidence that justifies it, or the graph becomes
        # unauditable the moment someone asks "on what grounds?".
        new_sources = store.sources(new_id)
        connection.execute(
            "INSERT OR IGNORE INTO edges"
            " (id, src_fact, dst_fact, etype, confidence, project_id, state,"
            "  resolution, created_by, evidence_ref, created_at)"
            " VALUES (?,?,?,'supersedes',1.0,?,'active',NULL,'extractor',?,?)",
            (
                f"e_{uuid.uuid4().hex[:16]}",
                new_id,
                old_id,
                fact.project_id,
                new_sources[0].block_id if new_sources else None,
                now_iso(),
            ),
        )