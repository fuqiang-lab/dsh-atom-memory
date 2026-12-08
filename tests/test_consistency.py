"""Consistency metrics (design §9).

Every test here pins one of the five P3 exit gates, because the point of the module is
to make "is the memory still trustworthy after an edit" a number rather than an opinion.
The one thing these tests refuse to allow is a fabricated zero: an unmeasured metric must
report ``None``, and a measured one must move when the thing it measures moves.
"""

from __future__ import annotations

import pytest

from ams.consistency import (
    DANGLING_GATE,
    DIRTY_HOPS,
    ConsistencyReport,
    RepairLevel,
    audit,
    dirty_fact_ids,
)
from ams.edges import EdgeGenerator
from ams.lifecycle import invalidate
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.provenance import BlockState, reconcile_block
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
    predicate: str = "状态",
    object_: str = "x",
    anchors=(),
    day: str = "2026-12-08",
    block_id: str | None = None,
) -> str:
    block = block_id or f"b{len(statement)}{abs(hash(statement)) % 10**6}"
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
        predicate=predicate,
        object_=object_,
        valid_from=day,
        entity_anchors=anchors,
    )
    return store.add(fact).fact.fact_id


def _graph(store: FactStore) -> list[str]:
    """A small, connected, clean graph: three facts on one anchor."""
    return [
        _add(store, "插件计划上线", subject="插件", anchors=("插件",)),
        _add(store, "插件评审完成", subject="插件评审", anchors=("插件",), day="2026-12-09"),
        _add(store, "插件灰度完成", subject="插件灰度", anchors=("插件",), day="2026-12-10"),
    ]


# --------------------------------------------------------------- the clean case


def test_clean_graph_breaches_nothing(store: FactStore) -> None:
    _graph(store)
    EdgeGenerator(store).generate()
    report = audit(store)

    assert report.facts == 3
    assert report.edges_active > 0
    assert report.dangling == 0
    assert report.unreferenced == 0
    assert report.breaches() == []
    assert report.escalate() is RepairLevel.NONE


def test_empty_store_is_clean_not_undefined(store: FactStore) -> None:
    report = audit(store)
    assert report.facts == 0
    assert report.dangling_edge_rate == 0.0
    assert report.orphan_active_rate == 0.0
    assert report.tombstone_density == 0.0
    assert report.escalate() is RepairLevel.NONE


# ------------------------------------------- the mismatch rate must not lie


def test_mismatch_rate_is_none_when_the_source_was_not_read(store: FactStore) -> None:
    """Unmeasured is not zero. A fabricated 0.0 would pass the gate P3 exists for."""
    _graph(store)
    report = audit(store)
    assert report.evidence_mismatch_rate is None
    assert report.provenance_coverage is None
    assert "evidence_mismatch_rate" in report.as_dict()


def test_mismatch_rate_is_measured_against_the_current_source(store: FactStore) -> None:
    _graph(store)
    EdgeGenerator(store).generate()
    current = {
        row["block_id"]: BlockState(block_id=row["block_id"], block_hash=row["block_hash"])
        for row in store.db.connection.execute(
            "SELECT block_id, block_hash FROM fact_sources"
        ).fetchall()
    }

    clean = audit(store, current=current)
    assert clean.evidence_mismatch_rate == 0.0
    assert clean.provenance_coverage == 1.0
    assert clean.breaches() == []

    for block_id in current:
        current[block_id] = BlockState(block_id=block_id, block_hash="edited")
    dirty = audit(store, current=current)
    assert dirty.evidence_mismatch_rate == 1.0
    assert "evidence_mismatch" in dirty.breaches()
    assert dirty.escalate() is RepairLevel.REBUILD


# ------------------------------------------------------------------ dangling


def test_vanished_block_makes_an_edge_dangling(store: FactStore) -> None:
    """The metric is about the cited block disappearing, not about the edge's neighbours."""
    ids = _graph(store)
    EdgeGenerator(store).generate()
    cited = store.db.connection.execute(
        "SELECT evidence_ref FROM edges WHERE state = 'active' LIMIT 1"
    ).fetchone()["evidence_ref"]
    # Simulate the block leaving the evidence table: the edge now cites nothing that
    # exists, which is what an in-place rewrite of the source looks like from here.
    store.db.connection.execute(
        "DELETE FROM fact_sources WHERE block_id = ?", (cited,)
    ).connection.commit()

    report = audit(store)
    assert report.dangling > 0
    assert "dangling_edges" in report.breaches()
    assert report.escalate() is RepairLevel.RELINK


def test_dangling_gate_is_five_percent(store: FactStore) -> None:
    """One dangling edge out of many is tolerable; the gate must be a rate, not a count."""
    assert DANGLING_GATE == 0.05
    a = _add(store, "甲", subject="a", block_id="blk-a")
    for index in range(40):
        b = _add(store, f"乙{index}", subject=f"b{index}", block_id=f"blk-b{index}")
        record_edge(store, src_fact=a, dst_fact=b, etype="refines", evidence_ref=f"blk-b{index}")
    # One edge that cites a block nothing else mentions: the only dangling one.
    b0 = store.db.connection.execute("SELECT id FROM facts WHERE subject_norm = 'b0'").fetchone()[0]
    record_edge(store, src_fact=a, dst_fact=b0, etype="supports", evidence_ref="blk-missing")

    report = audit(store)
    assert report.edges_active == 41
    assert report.dangling == 1
    assert report.dangling_edge_rate < DANGLING_GATE
    assert "dangling_edges" not in report.breaches()


def test_unreferenced_edge_escalates_to_rebuild(store: FactStore) -> None:
    """A write-path defect cannot be relinked: there is no citation to re-point."""
    a = _add(store, "甲", subject="a")
    b = _add(store, "乙", subject="b")
    record_edge(store, src_fact=a, dst_fact=b, etype="refines")

    report = audit(store)
    assert report.unreferenced == 1
    assert report.dangling == 0
    assert "unreferenced_edges" in report.breaches()
    assert report.escalate() is RepairLevel.REBUILD


def test_stale_pending_is_the_cheapest_breach(store: FactStore) -> None:
    """An edge that says "live" about a dead endpoint is a level-1 problem, not a rebuild."""
    ids = _graph(store)
    EdgeGenerator(store).generate()
    assert audit(store).stale_pending == 0

    fact = store.get(ids[0])
    store.db.connection.execute(
        "UPDATE facts SET validity = ? WHERE id = ?", (str(invalidate(fact).validity), ids[0])
    ).connection.commit()

    report = audit(store)
    assert report.stale_pending >= 1
    assert "stale_edges" in report.breaches()
    assert report.escalate() is RepairLevel.RELINK


# -------------------------------------------------------------------- orphans


def test_orphan_active_counts_facts_no_edge_touches(store: FactStore) -> None:
    _add(store, "孤立事实", subject="孤", anchors=("无人共享",), day="2026-12-08")
    assert audit(store).orphan_active == 1
    assert audit(store).orphan_active_rate == 1.0


def test_connected_facts_are_not_orphans(store: FactStore) -> None:
    _graph(store)
    EdgeGenerator(store).generate()
    assert audit(store).orphan_active == 0


def test_orphan_rate_gate_escalates_to_reextract(store: FactStore) -> None:
    """Connecting an orphan means creating an edge, which is re-derivation, not relinking."""
    for index in range(4):
        _add(store, f"孤立{index}", subject=f"孤{index}", anchors=(f"独{index}",))
    report = audit(store)
    assert report.orphan_active_rate > 0.30
    assert "orphan_active" in report.breaches()
    assert report.escalate() is RepairLevel.REEXTRACT


# ---------------------------------------------------------------- tombstones


def test_tombstone_density_rises_on_deletion_and_the_fact_survives(store: FactStore) -> None:
    _graph(store)
    first = store.sources(store.db.connection.execute("SELECT id FROM facts").fetchone()[0])[0]
    assert audit(store).tombstone_density == 0.0

    reconcile_block(store, block_id=first.block_id, current_hash=None)

    report = audit(store)
    assert report.tombstoned == 1
    assert report.facts == 3, "a deleted block tombstones facts, it does not remove them"
    assert report.tombstone_density == pytest.approx(1 / 3)


# ------------------------------------------------------------- dirty subgraph


def test_dirty_subgraph_covers_neighbours_within_two_hops(store: FactStore) -> None:
    """The level-2 decision needs the neighbourhood size, bounded by depth not by budget."""
    seeds = _graph(store)
    for index in range(4):
        _add(
            store,
            f"下游{index}",
            subject=f"下游{index}",
            anchors=("插件",),
            day=f"2026-12-{11 + index}",
        )
    EdgeGenerator(store).generate()
    assert audit(store).dirty_subgraph == 0

    fact = store.get(seeds[0])
    store.db.connection.execute(
        "UPDATE facts SET validity = ? WHERE id = ?", (str(invalidate(fact).validity), seeds[0])
    ).connection.commit()

    report = audit(store)
    assert report.dirty_facts == 1
    assert report.dirty_subgraph >= 2, "the invalidated fact and at least one neighbour"
    assert report.dirty_subgraph <= report.facts


def test_dirty_walk_terminates_on_a_cycle(store: FactStore) -> None:
    """A consistency check that can hang is worse than no consistency check."""
    ids = _graph(store)
    EdgeGenerator(store).generate()
    # Hand-build a cycle, which the generator would never emit.
    record_edge(store, src_fact=ids[2], dst_fact=ids[0], etype="depends_on", evidence_ref="blk")
    fact = store.get(ids[0])
    store.db.connection.execute(
        "UPDATE facts SET validity = ? WHERE id = ?", (str(invalidate(fact).validity), ids[0])
    ).connection.commit()

    report = audit(store)
    assert report.dirty_subgraph == report.facts


def test_dirty_fact_ids_are_deterministic(store: FactStore) -> None:
    ids = _graph(store)
    for fact_id in ids:
        fact = store.get(fact_id)
        store.db.connection.execute(
            "UPDATE facts SET validity = ? WHERE id = ?", (str(invalidate(fact).validity), fact_id)
        ).connection.commit()
    first = dirty_fact_ids(store)
    assert sorted(first) == sorted(ids)
    assert first == dirty_fact_ids(store)


# --------------------------------------------------------------- serialisation


def test_report_serialises_every_gate(store: FactStore) -> None:
    _graph(store)
    EdgeGenerator(store).generate()
    payload = audit(store).as_dict()
    for key in (
        "dangling_edge_rate",
        "unreferenced_edge_rate",
        "orphan_active_rate",
        "tombstone_density",
        "dirty_subgraph",
        "evidence_mismatch_rate",
        "breaches",
        "repair_level",
    ):
        assert key in payload
    assert payload["repair_level"] == int(RepairLevel.NONE)


def test_report_is_frozen(store: FactStore) -> None:
    report = ConsistencyReport()
    with pytest.raises(Exception):
        report.facts = 3  # type: ignore[misc]
    assert DIRTY_HOPS == 2
