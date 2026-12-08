"""The three-level repair ladder (design §9).

Two of the five P3 gates live here: "修复幂等" and the prohibition on deleting edges when
repair fails. Both are tested by measuring the derived layer, not by reading the report:
a repair that reports "changed 0" and quietly dropped five edges would pass a report-only
test.
"""

from __future__ import annotations

import pytest

from ams.consistency import RepairLevel, audit
from ams.edges import EdgeGenerator
from ams.lifecycle import invalidate
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.provenance import BlockState, reconcile_block
from ams.rebuild import history, pending
from ams.repair import REGENERABLE_TYPES, operator_repair, repair
from ams.storage.db import Database
from ams.store import FactStore, build_fact, record_edge


@pytest.fixture()
def store() -> FactStore:
    database = Database.in_memory()
    database.migrate()
    return FactStore(database)


def _add(
    store: FactStore,
    statement: str,
    *,
    subject: str,
    anchors=(),
    day: str = "2026-12-08",
    block_id: str | None = None,
) -> str:
    block = block_id or f"b{abs(hash(statement)) % 10**7}"
    fact = build_fact(
        statement=statement,
        sources=(
            FactSource(
                file_path="sessions/s1.md",
                block_id=block,
                block_hash="h",
                char_start=0,
                char_end=max(1, len(statement)),
            ),
        ),
        project_id="p1",
        fact_type=FactType.PLAN,
        attributed_to=AttributedTo.USER,
        subject=subject,
        predicate="状态",
        object_="x",
        valid_from=day,
        entity_anchors=anchors,
    )
    return store.add(fact).fact.fact_id


def _graph(store: FactStore) -> list[str]:
    ids = [
        _add(store, "插件计划上线", subject="插件", anchors=("插件",), block_id="blk-a"),
        _add(
            store,
            "插件评审完成",
            subject="插件评审",
            anchors=("插件",),
            day="2026-12-09",
            block_id="blk-b",
        ),
        _add(
            store,
            "插件灰度完成",
            subject="插件灰度",
            anchors=("插件",),
            day="2026-12-10",
            block_id="blk-c",
        ),
    ]
    EdgeGenerator(store).generate()
    return ids


def _edge_set(store: FactStore) -> set[tuple[str, str, str, str, str | None]]:
    rows = store.db.connection.execute(
        "SELECT src_fact, dst_fact, etype, state, evidence_ref FROM edges"
    ).fetchall()
    return {
        (row["src_fact"], row["dst_fact"], row["etype"], row["state"], row["evidence_ref"])
        for row in rows
    }


def _current(store: FactStore, /, **overrides: str) -> dict[str, BlockState]:
    """The source as it is now: recorded hashes, with any edit applied on top."""
    current = {
        row["block_id"]: row["block_hash"]
        for row in store.db.connection.execute(
            "SELECT block_id, block_hash FROM fact_sources"
        ).fetchall()
    }
    current.update(overrides)
    return {
        block_id: BlockState(block_id=block_id, block_hash=block_hash)
        for block_id, block_hash in current.items()
    }


# --------------------------------------------------------------- the clean case


def test_repair_on_a_healthy_store_does_nothing(store: FactStore) -> None:
    _graph(store)
    before = _edge_set(store)
    report = repair(store, current=_current(store))

    assert report.level is RepairLevel.NONE
    assert report.attempts == []
    assert report.changed is False
    assert report.resolved
    assert _edge_set(store) == before


# ------------------------------------------------------------------ idempotence


def test_repair_is_idempotent_after_a_relink(store: FactStore) -> None:
    """Run it twice: the second run has nothing over threshold and must not touch anything."""
    _graph(store)
    store.db.connection.execute(
        "UPDATE edges SET evidence_ref = 'blk-vanished' WHERE etype = 'same_entity'"
    ).connection.commit()

    first = repair(store, current=_current(store))
    assert first.level is RepairLevel.RELINK
    assert first.relinked >= 1
    healed = _edge_set(store)

    second = repair(store, current=_current(store))
    assert second.changed is False
    assert second.level is RepairLevel.NONE
    assert _edge_set(store) == healed


def test_repair_is_idempotent_after_a_full_rebuild(store: FactStore) -> None:
    _graph(store)
    store.db.connection.execute(
        "UPDATE edges SET evidence_ref = 'blk-gone' WHERE etype = 'same_entity'"
    ).connection.commit()
    # A write-path defect forces level 3 rather than level 1.
    record_edge(store, src_fact=_first(store), dst_fact=_second(store), etype="refines")

    first = operator_repair(store, current=_current(store))
    assert RepairLevel.REBUILD in first.attempts
    healed = _edge_set(store)

    second = operator_repair(store, current=_current(store))
    assert second.changed is False
    assert _edge_set(store) == healed


# ---------------------------------------------------------------------- relink


def test_relink_repoints_at_a_block_that_exists(store: FactStore) -> None:
    _graph(store)
    store.db.connection.execute(
        "UPDATE edges SET evidence_ref = 'blk-vanished' WHERE etype = 'same_entity'"
    ).connection.commit()
    assert audit(store).dangling > 0

    report = repair(store, current=_current(store))
    assert report.relinked > 0
    assert audit(store).dangling == 0
    assert report.resolved


def test_relink_marks_dead_endpoints_stale_without_deleting(store: FactStore) -> None:
    ids = _graph(store)
    before = len(_edge_set(store))
    fact = store.get(ids[0])
    store.db.connection.execute(
        "UPDATE facts SET validity = ? WHERE id = ?", (str(invalidate(fact).validity), ids[0])
    ).connection.commit()

    report = repair(store, current=_current(store))
    assert report.stale_marked >= 1
    states = {row[3] for row in _edge_set(store)}
    assert "stale" in states
    assert len(_edge_set(store)) == before, "repair must not delete edges"


def test_unrepairable_edge_is_kept_and_counted(store: FactStore) -> None:
    """An edge nothing can cite is reported, never dropped."""
    a = _add(store, "甲", subject="a", block_id="blk-a")
    b = _add(store, "乙", subject="b", block_id="blk-b")
    record_edge(store, src_fact=a, dst_fact=b, etype="refines", evidence_ref="blk-nope")
    before = len(_edge_set(store))

    store.db.connection.execute("DELETE FROM fact_sources").connection.commit()
    report = repair(store, max_level=RepairLevel.RELINK)

    assert report.unrepairable >= 1
    assert len(_edge_set(store)) == before


# ------------------------------------------------------------------ re-extract


def test_level_two_reactivates_only_when_the_source_came_back(store: FactStore) -> None:
    ids = _graph(store)
    reconcile_block(store, block_id="blk-a", current_hash="edited")
    assert store.get(ids[0]).validity == "invalidated"

    # Source still different: nothing to reactivate, and the mismatch is now visible.
    edited = operator_repair(store, current=_current(store, **{"blk-a": "edited"}))
    assert edited.reactivated == 0
    assert store.get(ids[0]).validity == "invalidated"
    assert edited.after.evidence_mismatch_rate == pytest.approx(1 / 3)

    # Source restored to the recorded hash: the fact is usable again.
    restored = operator_repair(store, current=_current(store))
    assert restored.reactivated == 1
    assert store.get(ids[0]).validity == "valid"


def test_level_two_refuses_to_guess_without_the_source(store: FactStore) -> None:
    ids = _graph(store)
    reconcile_block(store, block_id="blk-a", current_hash="edited")

    report = operator_repair(store, current=None)
    assert report.reactivated == 0
    assert store.get(ids[0]).validity == "invalidated"
    assert any("no current source" in note for note in report.notes)


def test_level_two_wakes_edges_of_a_reactivated_fact(store: FactStore) -> None:
    """A fact that is valid again but has no live edge shows up as an orphan."""
    ids = _graph(store)
    current = _current(store)
    fact = store.get(ids[0])
    store.db.connection.execute(
        "UPDATE facts SET validity = ? WHERE id = ?", (str(invalidate(fact).validity), ids[0])
    ).connection.commit()
    store.db.connection.execute("UPDATE edges SET state = 'stale'").connection.commit()

    report = operator_repair(store, current=current)
    assert report.reactivated == 1
    assert report.rewoken >= 1
    assert audit(store).orphan_active == 0


def test_level_two_creates_a_rebuild_record(store: FactStore) -> None:
    _graph(store)
    store.db.connection.execute(
        "UPDATE edges SET evidence_ref = 'blk-vanished' WHERE etype = 'same_entity'"
    ).connection.commit()
    record_edge(store, src_fact=_first(store), dst_fact=_second(store), etype="refines")
    report = operator_repair(store, current=_current(store))

    assert report.rebuild_ids
    rows = [row for row in history(store) if row["id"] in report.rebuild_ids]
    assert rows
    assert all(row["trigger"] == "operator_confirm" for row in rows)
    assert all(row["finished_at"] is not None for row in rows)


def test_automatic_repair_does_not_rebuild(store: FactStore) -> None:
    """G5: invalidation is automatic, rebuilding is not. The default must respect that."""
    _graph(store)
    record_edge(store, src_fact=_first(store), dst_fact=_second(store), etype="refines")
    report = repair(store, current=_current(store))

    assert RepairLevel.REBUILD not in report.attempts
    assert report.resolved is False
    assert any("queued" in note for note in report.notes)


def test_automatic_repair_queues_the_operator_once(store: FactStore) -> None:
    _graph(store)
    record_edge(store, src_fact=_first(store), dst_fact=_second(store), etype="refines")
    repair(store, current=_current(store))
    pending_after_first = len(pending(store))
    repair(store, current=_current(store))

    assert pending_after_first >= 1
    assert len(pending(store)) == pending_after_first, "re-running must not grow the queue"


# -------------------------------------------------------------------- rebuild


def test_full_rebuild_preserves_recorded_observations(store: FactStore) -> None:
    """``contradicts`` is something the store saw. Re-derivation cannot rediscover it."""
    a = _add(store, "插件周四上线", subject="插件", block_id="blk-a")
    b = store.add(
        build_fact(
            statement="插件周五上线",
            sources=(
                FactSource(
                    file_path="sessions/s1.md",
                    block_id="blk-b",
                    block_hash="h",
                    char_start=0,
                    char_end=6,
                ),
            ),
            project_id="p1",
            fact_type=FactType.PLAN,
            attributed_to=AttributedTo.USER,
            subject="插件",
            predicate="状态",
            object_="周五",
            valid_from="2026-12-08",
        )
    )
    assert b.contradiction_with, "the store should have recorded the contradiction"
    record_edge(store, src_fact=a, dst_fact=b.fact.fact_id, etype="refines")

    repair(store, current=_current(store))
    types = {
        row["etype"]
        for row in store.db.connection.execute("SELECT etype FROM edges").fetchall()
    }
    assert "contradicts" in types


def test_regenerable_types_exclude_supersedes(store: FactStore) -> None:
    """Deleting supersedes and re-deriving it would erase every supersession ever made."""
    assert REGENERABLE_TYPES == ("same_entity", "before")


def test_full_rebuild_leaves_a_snapshot_to_roll_back_to(store: FactStore) -> None:
    _graph(store)
    report = operator_repair(store, current=_current(store), level=RepairLevel.REBUILD)
    assert report.rebuild_ids

    from ams.rebuild import has_snapshot

    assert all(has_snapshot(store, rebuild_id) for rebuild_id in report.rebuild_ids)


# ------------------------------------------------------------------- reporting


def test_report_serialises_the_ladder(store: FactStore) -> None:
    _graph(store)
    store.db.connection.execute(
        "UPDATE edges SET evidence_ref = 'blk-vanished' WHERE etype = 'same_entity'"
    ).connection.commit()
    payload = repair(store, current=_current(store)).as_dict()
    for key in ("level", "attempts", "relinked", "changed", "resolved", "before", "after"):
        assert key in payload
    assert payload["before"] != payload["after"]


def _first(store: FactStore) -> str:
    return store.db.connection.execute("SELECT id FROM facts LIMIT 1").fetchone()[0]


def _second(store: FactStore) -> str:
    return store.db.connection.execute("SELECT id FROM facts LIMIT 1 OFFSET 1").fetchone()[0]
