"""Rebuild snapshots and rollback (design G5, §9).

The P3 gate is "重建可回滚". A test that only checks "rollback returns ok" would pass
against a rollback that does nothing, so every test here compares the *actual derived
state* before and after: the edge set and the three state axes.
"""

from __future__ import annotations

import pytest

from ams.edges import EdgeGenerator
from ams.errors import ProvenanceError
from ams.lifecycle import invalidate
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.rebuild import (
    LEVEL_REBUILD,
    LEVEL_REEXTRACT,
    LEVEL_RELINK,
    abandon,
    begin,
    commit,
    has_snapshot,
    history,
    pending,
    rollback,
)
from ams.storage.db import Database
from ams.store import FactStore, build_fact, record_edge


@pytest.fixture()
def store() -> FactStore:
    database = Database.in_memory()
    database.migrate()
    return FactStore(database)


def _add(store: FactStore, statement: str, *, subject: str, anchors=(), day="2026-12-08") -> str:
    block = f"b{abs(hash(statement)) % 10**7}"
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
        _add(store, "插件计划上线", subject="插件", anchors=("插件",)),
        _add(store, "插件评审完成", subject="插件评审", anchors=("插件",), day="2026-12-09"),
        _add(store, "插件灰度完成", subject="插件灰度", anchors=("插件",), day="2026-12-10"),
    ]
    EdgeGenerator(store).generate()
    return ids


def _edge_set(store: FactStore) -> set[tuple[str, str, str, str]]:
    rows = store.db.connection.execute(
        "SELECT src_fact, dst_fact, etype, state FROM edges"
    ).fetchall()
    return {(row["src_fact"], row["dst_fact"], row["etype"], row["state"]) for row in rows}


def _states(store: FactStore) -> dict[str, tuple[str, str, str]]:
    rows = store.db.connection.execute(
        "SELECT id, lifecycle, validity, visibility FROM facts"
    ).fetchall()
    return {
        row["id"]: (row["lifecycle"], row["validity"], row["visibility"]) for row in rows
    }


# ------------------------------------------------------------------- the promise


def test_rollback_restores_the_exact_edge_set(store: FactStore) -> None:
    _graph(store)
    before = _edge_set(store)
    handle = begin(store, trigger="operator_confirm", level=LEVEL_REBUILD, scope="all")

    # A rebuild that mangles the graph: rewrite every edge as stale.
    store.db.connection.execute("UPDATE edges SET state = 'stale'").connection.commit()
    record_edge(
        store,
        src_fact=store.db.connection.execute("SELECT id FROM facts LIMIT 1").fetchone()[0],
        dst_fact=store.db.connection.execute("SELECT id FROM facts LIMIT 1 OFFSET 1").fetchone()[0],
        etype="supports",
        evidence_ref="b1",
    )
    commit(store, handle)

    report = rollback(store, handle.rebuild_id)
    assert report.ok
    assert _edge_set(store) == before


def test_rollback_restores_validity(store: FactStore) -> None:
    ids = _graph(store)
    before = _states(store)
    handle = begin(store, trigger="operator_confirm", level=LEVEL_REBUILD, scope="all")

    fact = store.get(ids[0])
    store.db.connection.execute(
        "UPDATE facts SET validity = ? WHERE id = ?", (str(invalidate(fact).validity), ids[0])
    ).connection.commit()
    assert _states(store) != before

    rollback(store, handle.rebuild_id)
    assert _states(store) == before


def test_rollback_drops_edges_the_rebuild_added(store: FactStore) -> None:
    """Only deleting is a half-rollback: an added edge is part of the change set too."""
    ids = _graph(store)
    handle = begin(store, trigger="operator_confirm", level=LEVEL_REBUILD, scope="all")
    record_edge(store, src_fact=ids[0], dst_fact=ids[1], etype="depends_on", evidence_ref="b1")
    added = len(_edge_set(store))
    assert added > len(_edge_set(store)) - 1

    report = rollback(store, handle.rebuild_id)
    assert report.edges_dropped >= 1
    assert all(row[2] != "depends_on" for row in _edge_set(store))


def test_rollback_is_recorded_as_its_own_entry(store: FactStore) -> None:
    _graph(store)
    handle = begin(store, trigger="operator_confirm", level=LEVEL_REBUILD, scope="all")
    commit(store, handle)
    rollback(store, handle.rebuild_id, reason="bad extraction")

    rows = history(store)
    rollbacks = [row for row in rows if row["trigger"] == "rollback"]
    assert len(rollbacks) == 1
    assert rollbacks[0]["parent_id"] == handle.rebuild_id
    # The original entry keeps its own result: a rollback happened, it did not un-happen.
    original = [row for row in rows if row["id"] == handle.rebuild_id][0]
    assert original["result"] == "ok"
    assert original["finished_at"] is not None


def test_snapshot_survives_the_rebuild_it_undid(store: FactStore) -> None:
    """Deleting the snapshot on rollback would make the log unverifiable later."""
    _graph(store)
    handle = begin(store, trigger="operator_confirm", level=LEVEL_REBUILD, scope="all")
    rollback(store, handle.rebuild_id)
    assert has_snapshot(store, handle.rebuild_id)


def test_rolling_back_twice_leaves_the_same_state(store: FactStore) -> None:
    _graph(store)
    before = _edge_set(store)
    handle = begin(store, trigger="operator_confirm", level=LEVEL_REBUILD, scope="all")
    store.db.connection.execute("DELETE FROM edges").connection.commit()

    rollback(store, handle.rebuild_id)
    once = (_edge_set(store), _states(store))
    rollback(store, handle.rebuild_id)
    assert (_edge_set(store), _states(store)) == once
    assert once[0] == before


# --------------------------------------------------------------- failure paths


def test_unknown_rebuild_cannot_be_rolled_back(store: FactStore) -> None:
    with pytest.raises(ProvenanceError):
        rollback(store, "rb_nope")


def test_rollback_without_a_snapshot_reports_that_it_did_nothing(store: FactStore) -> None:
    _graph(store)
    store.db.connection.execute(
        "INSERT INTO rebuild_log (id, trigger, scope, level, started_at, finished_at, result)"
        " VALUES ('rb_manual','operator_confirm','x',1,'2026-12-08T00:00:00Z',"
        " '2026-12-08T00:00:01Z','ok')"
    ).connection.commit()

    report = rollback(store, "rb_manual")
    assert report.ok is False
    assert "no snapshot" in report.notes[0]


def test_abandoned_rebuild_is_marked_failed_and_reverted(store: FactStore) -> None:
    """§9 forbids the easy ending: a failed repair does not get to delete its edges."""
    _graph(store)
    before = _edge_set(store)
    handle = begin(store, trigger="operator_confirm", level=LEVEL_REEXTRACT, scope="dirty")
    store.db.connection.execute("DELETE FROM edges").connection.commit()

    report = abandon(store, handle, reason="extractor crashed")
    assert report.ok
    assert _edge_set(store) == before

    row = store.db.connection.execute(
        "SELECT finished_at, result FROM rebuild_log WHERE id = ?", (handle.rebuild_id,)
    ).fetchone()
    assert row["finished_at"] is not None
    assert row["result"].startswith("failed")


def test_illegal_undo_is_refused_not_forced(store: FactStore) -> None:
    """A tombstone is an audit anchor. A rollback must not resurrect content."""
    ids = _graph(store)
    handle = begin(store, trigger="operator_confirm", level=LEVEL_REBUILD, scope="all")
    store.db.connection.execute(
        "UPDATE facts SET visibility = 'tombstoned' WHERE id = ?", (ids[0],)
    ).connection.commit()

    report = rollback(store, handle.rebuild_id)
    assert report.ok
    row = store.db.connection.execute(
        "SELECT visibility FROM facts WHERE id = ?", (ids[0],)
    ).fetchone()
    assert row["visibility"] == "tombstoned", "the state machine governs rollback too"


# -------------------------------------------------------------- pending queue


def test_pending_lists_unclosed_rebuilds(store: FactStore) -> None:
    _graph(store)
    handle = begin(store, trigger="operator_confirm", level=LEVEL_REBUILD, scope="all")
    assert [row["id"] for row in pending(store)] == [handle.rebuild_id]
    commit(store, handle)
    assert pending(store) == []


def test_scoped_snapshot_leaves_other_edges_alone(store: FactStore) -> None:
    """A level-1 relink touches one neighbourhood; a rollback must not touch the rest."""
    ids = _graph(store)
    outsider = [
        _add(store, "无关甲", subject="无关", anchors=("无关",), day="2026-12-20"),
        _add(store, "无关乙", subject="无关乙", anchors=("无关",), day="2026-12-21"),
    ]
    record_edge(
        store, src_fact=outsider[0], dst_fact=outsider[1], etype="supports", evidence_ref="b"
    )
    untouched = {
        row
        for row in _edge_set(store)
        if row[0] in outsider or row[1] in outsider
    }
    assert untouched

    handle = begin(
        store, trigger="operator_confirm", level=LEVEL_RELINK, scope="one fact", fact_ids=[ids[0]]
    )
    record_edge(store, src_fact=ids[0], dst_fact=ids[1], etype="refines", evidence_ref="b")
    rollback(store, handle.rebuild_id)

    survivors = {row for row in _edge_set(store) if row[0] in outsider or row[1] in outsider}
    assert survivors == untouched


def test_snapshot_records_both_kinds_for_scoped_facts(store: FactStore) -> None:
    ids = _graph(store)
    handle = begin(
        store, trigger="operator_confirm", level=LEVEL_RELINK, scope="one", fact_ids=[ids[0]]
    )
    kinds = {
        row["kind"]
        for row in store.db.connection.execute(
            "SELECT kind FROM rebuild_snapshots WHERE rebuild_id = ?", (handle.rebuild_id,)
        ).fetchall()
    }
    assert kinds == {"fact_state", "edge"}
