"""Provenance triage tests (design G5).

The asymmetry is the thing under test: invalidation is automatic, rebuilding is not.
Each of the four source-change classes must map to exactly one action, and the two
metrics must not be able to hide a violation by moving rows between denominators.
"""

from __future__ import annotations

import pytest

from ams.blocks import segment_session
from ams.models.fact import AttributedTo, FactSource, FactType, Validity, Visibility
from ams.provenance import (
    BlockState,
    SourceChange,
    provenance_metrics,
    queue_operator_review,
    reconcile_block,
    reconcile_session,
    verify_fact,
)
from ams.store import FactStore, build_fact
from ams.storage.db import open_database

SESSION = "## 轮次 1\n\n### User\n插件计划周四上线。\n"


@pytest.fixture
def store() -> FactStore:
    db = open_database(":memory:")
    db.migrate()
    return FactStore(db)


def add_fact(store: FactStore, block, *, statement: str = "插件计划周四上线", object_: str = "周四"):
    source = FactSource(
        file_path=block.file_path,
        block_id=block.block_id,
        block_hash=block.block_hash,
        char_start=block.char_start,
        char_end=block.char_start + 8,
    )
    fact = build_fact(
        statement=statement,
        sources=[source],
        project_id="p",
        fact_type=FactType.PLAN,
        attributed_to=AttributedTo.USER,
        subject="插件",
        predicate="上线",
        object_=object_,
        valid_from="2026-12-08T00:00:00Z",
    )
    return store.add(fact).fact


def current_of(blocks) -> dict[str, BlockState]:
    return {b.block_id: BlockState(block_id=b.block_id, block_hash=b.block_hash) for b in blocks}


# ------------------------------------------------------------------ append


def test_new_block_is_an_append(store: FactStore) -> None:
    blocks = segment_session(SESSION, "s1", file_path="s.md")
    report = reconcile_block(store, block_id=blocks[0].block_id, current_hash=blocks[0].block_hash)
    assert report.action is SourceChange.APPEND


def test_unchanged_block_keeps_facts_valid(store: FactStore) -> None:
    blocks = segment_session(SESSION, "s1", file_path="s.md")
    fact = add_fact(store, blocks[0])
    report = reconcile_block(store, block_id=blocks[0].block_id, current_hash=blocks[0].block_hash)
    assert report.action is SourceChange.UNCHANGED
    assert store.get(fact.fact_id).validity is Validity.VALID


# -------------------------------------------------------------- in-place edit


def test_in_place_edit_invalidates_without_rebuilding(store: FactStore) -> None:
    """G5: invalidation is automatic; rebuilding needs an operator."""
    blocks = segment_session(SESSION, "s1", file_path="s.md")
    fact = add_fact(store, blocks[0])
    report = reconcile_block(store, block_id=blocks[0].block_id, current_hash="different-hash")
    assert report.action is SourceChange.IN_PLACE_EDIT
    assert report.invalidated == [fact.fact_id]
    assert store.get(fact.fact_id).validity is Validity.INVALIDATED
    # Nothing was re-extracted: the fact still exists, now unusable.
    assert store.count() == 1


def test_in_place_edit_preserves_the_evidence_row(store: FactStore) -> None:
    """An invalidated fact keeps its citation so the violation stays auditable."""
    blocks = segment_session(SESSION, "s1", file_path="s.md")
    fact = add_fact(store, blocks[0])
    reconcile_block(store, block_id=blocks[0].block_id, current_hash="different-hash")
    assert len(store.sources(fact.fact_id)) == 1


def test_already_invalidated_is_not_rewritten(store: FactStore) -> None:
    blocks = segment_session(SESSION, "s1", file_path="s.md")
    add_fact(store, blocks[0])
    reconcile_block(store, block_id=blocks[0].block_id, current_hash="x")
    report = reconcile_block(store, block_id=blocks[0].block_id, current_hash="y")
    assert report.action is SourceChange.IN_PLACE_EDIT
    assert report.invalidated == []
    assert report.reasons.get("already_invalidated") == 1


# ---------------------------------------------------------------- correction


def test_correction_supersedes_instead_of_invalidating(store: FactStore) -> None:
    blocks = segment_session(SESSION, "s1", file_path="s.md")
    fact = add_fact(store, blocks[0])
    report = reconcile_block(
        store,
        block_id=blocks[0].block_id,
        current_hash="changed",
        replaced_by="s1-t2-b0",
    )
    assert report.action is SourceChange.CORRECTION
    assert report.superseded == [fact.fact_id]
    assert store.get(fact.fact_id).validity is Validity.SUPERSEDED


# ------------------------------------------------------------------ deletion


def test_missing_block_tombstones_and_keeps_the_fact(store: FactStore) -> None:
    blocks = segment_session(SESSION, "s1", file_path="s.md")
    fact = add_fact(store, blocks[0])
    report = reconcile_block(store, block_id=blocks[0].block_id, current_hash=None)
    assert report.action is SourceChange.DELETED
    assert report.tombstoned == [fact.fact_id]
    stored = store.get(fact.fact_id)
    assert stored.visibility is Visibility.TOMBSTONED
    assert stored.lifecycle is not None


def test_tombstoning_is_idempotent(store: FactStore) -> None:
    blocks = segment_session(SESSION, "s1", file_path="s.md")
    add_fact(store, blocks[0])
    reconcile_block(store, block_id=blocks[0].block_id, current_hash=None)
    report = reconcile_block(store, block_id=blocks[0].block_id, current_hash=None)
    assert report.tombstoned == []
    assert report.reasons.get("already_tombstoned") == 1


# ------------------------------------------------------------ session level


def test_session_triage_classifies_every_block(store: FactStore) -> None:
    old_blocks = segment_session(SESSION, "s1", file_path="s.md")
    add_fact(store, old_blocks[0])
    previous = {b.block_id: b.block_hash for b in old_blocks}

    edited = SESSION.replace("周四", "周五")
    new_blocks = segment_session(edited, "s1", file_path="s.md")
    reports = reconcile_session(store, blocks=new_blocks, previous_hashes=previous)
    assert any(r.action is SourceChange.IN_PLACE_EDIT for r in reports)


def test_appending_a_round_leaves_earlier_facts_alone(store: FactStore) -> None:
    old_blocks = segment_session(SESSION, "s1", file_path="s.md")
    fact = add_fact(store, old_blocks[0])
    previous = {b.block_id: b.block_hash for b in old_blocks}

    extended = SESSION + "\n## 轮次 2\n\n### User\n继续。\n"
    new_blocks = segment_session(extended, "s1", file_path="s.md")
    reports = reconcile_session(store, blocks=new_blocks, previous_hashes=previous)
    assert SourceChange.IN_PLACE_EDIT not in {r.action for r in reports}
    assert store.get(fact.fact_id).validity is Validity.VALID


def test_removed_block_is_detected_at_session_level(store: FactStore) -> None:
    blocks = segment_session(SESSION, "s1", file_path="s.md")
    add_fact(store, blocks[0])
    previous = {b.block_id: b.block_hash for b in blocks}
    reports = reconcile_session(store, blocks=[], previous_hashes=previous)
    assert [r.action for r in reports] == [SourceChange.DELETED]


# ------------------------------------------------------------------ metrics


def test_coverage_is_full_for_untouched_source(store: FactStore) -> None:
    blocks = segment_session(SESSION, "s1", file_path="s.md")
    add_fact(store, blocks[0])
    metrics = provenance_metrics(store, current_of(blocks))
    assert metrics["provenance_coverage"] == 1.0
    assert metrics["evidence_mismatch_rate"] == 0.0


def test_mismatch_rate_rises_rather_than_coverage_falling(store: FactStore) -> None:
    """The two metrics must not be able to hide a violation from each other."""
    blocks = segment_session(SESSION, "s1", file_path="s.md")
    add_fact(store, blocks[0])
    # The source really was edited, so the current hash differs from the cited one.
    reconcile_block(store, block_id=blocks[0].block_id, current_hash="edited")
    edited = current_of(blocks)
    edited[blocks[0].block_id] = BlockState(block_id=blocks[0].block_id, block_hash="edited")
    metrics = provenance_metrics(store, edited)
    assert metrics["provenance_coverage"] == 1.0
    assert metrics["evidence_mismatch_rate"] == pytest.approx(1.0)


def test_tombstoned_fact_is_mismatched_not_covered(store: FactStore) -> None:
    blocks = segment_session(SESSION, "s1", file_path="s.md")
    add_fact(store, blocks[0])
    # The block was deleted, so it is absent from the current source.
    reconcile_block(store, block_id=blocks[0].block_id, current_hash=None)
    metrics = provenance_metrics(store, {})
    assert metrics["evidence_mismatch_rate"] == pytest.approx(1.0)


def test_verify_fact_requires_every_source_to_resolve(store: FactStore) -> None:
    blocks = segment_session(SESSION, "s1", file_path="s.md")
    block = blocks[0]
    sources = [
        FactSource(file_path="s.md", block_id=block.block_id, block_hash=block.block_hash, char_start=0, char_end=8),
        FactSource(file_path="s.md", block_id="s1-t9-b0", block_hash="h", char_start=0, char_end=8),
    ]
    fact = build_fact(statement="跨块事实", sources=sources, project_id="p")
    store.add(fact)
    assert verify_fact(store, fact.fact_id, current_of(blocks)) is False
    partial = current_of(blocks)
    partial["s1-t9-b0"] = BlockState(block_id="s1-t9-b0", block_hash="h")
    assert verify_fact(store, fact.fact_id, partial) is True


# ------------------------------------------------------------ operator queue


def test_operator_review_queue_records_pending_work(store: FactStore) -> None:
    blocks = segment_session(SESSION, "s1", file_path="s.md")
    fact = add_fact(store, blocks[0])
    queue_operator_review(store, fact_ids=[fact.fact_id], reason="in_place_edit")
    row = store.db.connection.execute(
        "SELECT trigger, result, finished_at, level FROM rebuild_log"
    ).fetchone()
    assert tuple(row) == ("operator_confirm", "pending", None, 2)


def test_empty_review_queue_is_a_noop(store: FactStore) -> None:
    queue_operator_review(store, fact_ids=[], reason="nothing")
    assert store.db.connection.execute("SELECT COUNT(*) FROM rebuild_log").fetchone()[0] == 0