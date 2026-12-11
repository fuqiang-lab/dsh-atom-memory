"""The startup brief: four derived sections, no query, nothing arbitrated.

A session starts before any question exists, so the brief cannot be a recall result — ranking by
similarity to nothing returns the corpus in insertion order and calls it relevance. What it can be
is: what is blocked and ready (the existing derivation), what was recorded lately, what those are
attached to, and the last thing a compaction wrote down.

Each section has one rule worth pinning: the checkpoint is not repeated as recent work, a hop never
lands on a fact the reader may not see, and a hop in either direction counts.
"""

from __future__ import annotations

import pytest

from ams.brief import CHECKPOINT_EXTRACTOR, compose_brief, latest_checkpoint, one_hop, recent_facts
from ams.models.fact import AttributedTo, FactSource, FactType, Validity
from ams.storage.db import Database
from ams.store import FactStore, build_fact, record_edge


@pytest.fixture()
def store() -> FactStore:
    database = Database.in_memory()
    database.migrate()
    return FactStore(database)


def _fact(
    store: FactStore,
    statement: str,
    *,
    project: str = "p1",
    fact_type: FactType = FactType.PROGRESS,
    subject: str = "",
    predicate: str = "",
    object_: str = "",
    valid_from: str = "2026-12-08",
    recorded_at: str | None = None,
    extractor_version: str = "",
    attributed_to: AttributedTo = AttributedTo.USER,
):
    written = store.add(
        build_fact(
            statement=statement,
            sources=(FactSource("sessions/p1/s.md", "p1-t1-b0", "h", 0, 5),),
            project_id=project,
            fact_type=fact_type,
            attributed_to=attributed_to,
            subject=subject,
            predicate=predicate,
            object_=object_,
            valid_from=valid_from,
            extractor_version=extractor_version,
        ),
        recorded_at=recorded_at,
    )
    return written.fact


def test_the_four_sections_are_composed_from_the_graph(store):
    ready = _fact(
        store,
        "写迁移脚本",
        fact_type=FactType.PLAN,
        subject="迁移脚本",
        predicate="状态",
        object_="待写",
        recorded_at="2026-12-08T09:00:00Z",
    )
    blocker = _fact(
        store,
        "等 CI 通过",
        fact_type=FactType.BLOCKER,
        subject="CI",
        predicate="状态",
        object_="未通过",
        recorded_at="2026-12-08T09:00:00Z",
    )
    recent = _fact(store, "拆了迁移脚本", recorded_at="2026-12-10T09:00:00Z")
    neighbour = _fact(store, "回填走后台任务", fact_type=FactType.DECISION, recorded_at="2026-12-10T08:00:00Z")
    record_edge(store, src_fact=recent.fact_id, dst_fact=neighbour.fact_id, etype="refines")
    checkpoint = _fact(
        store,
        "检查点 p1 会话sess0001 compaction 第2轮",
        extractor_version=CHECKPOINT_EXTRACTOR,
        recorded_at="2026-12-10T10:00:00Z",
    )

    # One recent fact only, so the neighbour is not itself in the recent section: a fact that is
    # already shown is not a useful "related" row, and excluding it is the point of the seeds.
    brief = compose_brief(store, "p1", recent_limit=1)

    assert [fact["fact_id"] for fact in brief["active"]["ready"]] == [ready.fact_id]
    assert [fact["fact_id"] for fact in brief["active"]["blocked"]] == [blocker.fact_id]
    assert brief["checkpoint"]["fact_id"] == checkpoint.fact_id
    # The checkpoint is its own section, so it is not repeated as recent work.
    assert all(fact["fact_id"] != checkpoint.fact_id for fact in brief["recent"])
    assert [fact["fact_id"] for fact in brief["recent"]] == [recent.fact_id]
    # One hop from the recent fact, in the direction the edge actually points.
    assert [fact["fact_id"] for fact in brief["related"]] == [neighbour.fact_id]
    assert brief["related"][0]["via"] == "refines"
    assert brief["related"][0]["from"] == recent.fact_id


def test_recent_work_is_ordered_by_write_time_not_by_relevance(store):
    older = _fact(store, "先做的事", recorded_at="2026-12-09T09:00:00Z")
    newer = _fact(store, "后做的事", recorded_at="2026-12-11T09:00:00Z")
    brief = compose_brief(store, "p1")
    ids = [fact["fact_id"] for fact in brief["recent"]]
    assert ids.index(newer.fact_id) < ids.index(older.fact_id)


def test_recent_work_respects_the_bound(store):
    for index in range(6):
        _fact(store, f"第 {index} 件", recorded_at=f"2026-12-1{index}T09:00:00Z")
    assert len(recent_facts(store, "p1", limit=3)) == 3


def test_the_latest_checkpoint_is_the_newest_one_and_only_a_snapshot(store):
    _fact(store, "检查点 p1 会话s compaction 第1轮", extractor_version=CHECKPOINT_EXTRACTOR, recorded_at="2026-12-09T00:00:00Z")
    newest = _fact(store, "检查点 p1 会话s compaction 第2轮", extractor_version=CHECKPOINT_EXTRACTOR, recorded_at="2026-12-10T00:00:00Z")
    # A fact that merely *mentions* a checkpoint is not one: the version is the marker, not the text.
    _fact(store, "检查点 p1 会话s compaction 第9轮", recorded_at="2026-12-11T00:00:00Z")

    assert latest_checkpoint(store, "p1").fact_id == newest.fact_id
    assert latest_checkpoint(store, "other") is None


def test_a_hop_goes_in_both_directions_and_never_lands_on_hidden_content(store):
    seed = _fact(store, "任务", subject="任务", predicate="状态", object_="进行中")
    out_edge = _fact(store, "依赖项")
    in_edge = _fact(store, "依赖它的另一件事")
    record_edge(store, src_fact=seed.fact_id, dst_fact=out_edge.fact_id, etype="depends_on")
    record_edge(store, src_fact=in_edge.fact_id, dst_fact=seed.fact_id, etype="depends_on")

    related = one_hop(store, "p1", [seed.fact_id])
    assert {fact["fact_id"] for fact in related} == {out_edge.fact_id, in_edge.fact_id}

    # A restricted fact is reached by the edge but must not be shown: a hop is not an exemption.
    from ams import governance

    governance.restrict(store, out_edge.fact_id, reason="sensitive", actor="operator")
    related = one_hop(store, "p1", [seed.fact_id])
    assert [fact["fact_id"] for fact in related] == [in_edge.fact_id]


def test_a_hop_stays_inside_the_project_fence(store):
    seed = _fact(store, "任务", subject="任务", predicate="状态", object_="进行中")
    other = _fact(store, "另一个项目的事", project="p2")
    record_edge(store, src_fact=seed.fact_id, dst_fact=other.fact_id, etype="maps_to")
    assert one_hop(store, "p1", [seed.fact_id]) == []


def test_a_superseded_fact_is_neither_recent_nor_a_hop(store):
    superseded = _fact(store, "旧的做法", recorded_at="2026-12-10T09:00:00Z")
    store.db.connection.execute(
        "UPDATE facts SET validity = ? WHERE id = ?", (str(Validity.SUPERSEDED), superseded.fact_id)
    )
    seed = _fact(store, "任务", subject="任务", predicate="状态", object_="进行中")
    record_edge(store, src_fact=seed.fact_id, dst_fact=superseded.fact_id, etype="refines")

    brief = compose_brief(store, "p1")
    assert all(fact["fact_id"] != superseded.fact_id for fact in brief["recent"])
    assert one_hop(store, "p1", [seed.fact_id]) == []


def test_an_empty_project_still_answers(store):
    brief = compose_brief(store, "empty")
    assert brief["active"] == {"blocked": [], "ready": []}
    assert brief["recent"] == []
    assert brief["related"] == []
    assert brief["checkpoint"] is None
    assert brief["counts"] == {"blocked": 0, "ready": 0, "recent": 0, "related": 0}


def test_a_brief_needs_a_project(store):
    with pytest.raises(ValueError):
        compose_brief(store, "   ")
