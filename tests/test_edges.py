"""L2 edge generation tests.

The generator is where a knowledge graph most easily becomes a second, unauditable
source of truth. These tests pin the three rules that prevent it: edges cite evidence,
only structural relations are inferred, and nothing crosses a project fence.
"""

from __future__ import annotations

import pytest

from ams.edges import (
    ENTITY_LINK_WINDOW_DAYS,
    EdgeGenerator,
    dangling_edges,
    mark_stale,
    stale_edges,
)
from ams.index import Indexer
from ams.models.fact import AttributedTo, FactSource, FactType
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
    project_id: str = "p1",
    block_id: str | None = None,
) -> str:
    fact = build_fact(
        statement=statement,
        sources=(
            FactSource(
                file_path="sessions/s1.md",
                block_id=block_id or f"b-{abs(hash(statement)) % 10**8}",
                block_hash="h",
                char_start=0,
                char_end=max(1, len(statement)),
            ),
        ),
        project_id=project_id,
        fact_type=FactType.PLAN,
        attributed_to=AttributedTo.USER,
        subject=subject,
        predicate=predicate,
        object_=object_,
        valid_from=day,
        entity_anchors=anchors,
    )
    return store.add(fact).fact.fact_id


def _edges(store: FactStore) -> list[tuple[str, str, str]]:
    rows = store.db.connection.execute(
        "SELECT src_fact, dst_fact, etype FROM edges ORDER BY etype, src_fact"
    ).fetchall()
    return [(row["src_fact"], row["dst_fact"], row["etype"]) for row in rows]


# ------------------------------------------------------------- same_entity links


def test_shared_anchor_creates_one_directed_edge(store) -> None:
    a = _add(store, "插件计划周四周上线", subject="插件", anchors=("插件",))
    b = _add(store, "插件代码评审完成", subject="插件评审", anchors=("插件",), day="2026-12-09")

    EdgeGenerator(store).generate()
    edges = _edges(store)
    assert edges == [(a, b, "same_entity")]


def test_edge_cites_evidence(store) -> None:
    _add(store, "插件计划周四周上线", subject="插件", anchors=("插件",), block_id="blk-a")
    _add(store, "插件代码评审完成", subject="插件评审", anchors=("插件",), day="2026-12-09", block_id="blk-b")

    EdgeGenerator(store).generate()
    row = store.db.connection.execute(
        "SELECT evidence_ref FROM edges WHERE etype = 'same_entity'"
    ).fetchone()
    assert row["evidence_ref"] == "blk-a"


def test_no_shared_anchor_no_edge(store) -> None:
    _add(store, "插件计划上线", subject="插件", anchors=("插件",))
    _add(store, "镜像站迁移", subject="镜像站", anchors=("镜像站",), day="2026-12-09")

    assert EdgeGenerator(store).generate().written == 0
    assert _edges(store) == []


def test_entity_links_never_cross_projects(store) -> None:
    _add(store, "插件计划上线", subject="插件", anchors=("插件",), project_id="p1")
    _add(store, "插件的另一个用法", subject="插件二", anchors=("插件",), project_id="p2")

    assert EdgeGenerator(store).generate().written == 0
    assert _edges(store) == []


def test_entity_links_respect_the_time_window(store) -> None:
    _add(store, "插件计划上线", subject="插件", anchors=("插件",), day="2026-01-01")
    _add(store, "插件评审完成", subject="插件评审", anchors=("插件",), day="2026-06-01")

    assert EdgeGenerator(store).generate().written == 0


def test_entity_links_inside_the_window(store) -> None:
    _add(store, "插件计划上线", subject="插件", anchors=("插件",), day="2026-01-01")
    _add(
        store,
        "插件评审完成",
        subject="插件评审",
        anchors=("插件",),
        day=f"2026-01-01",
    )
    # Same day is inside the window; a second fact on another day is the boundary case.
    _add(
        store,
        "插件打回重做",
        subject="插件返工",
        anchors=("插件",),
        day=f"2026-01-{1 + ENTITY_LINK_WINDOW_DAYS:02d}",
    )
    EdgeGenerator(store).generate()
    assert len([e for e in _edges(store) if e[2] == "same_entity"]) >= 2


def test_undated_facts_are_not_linked(store) -> None:
    """Without dates there is no way to judge proximity, so a link would be arbitrary."""
    fact = build_fact(
        statement="插件计划上线",
        sources=(FactSource("s.md", "b1", "h", 0, 5),),
        project_id="p1",
        fact_type=FactType.PLAN,
        attributed_to=AttributedTo.USER,
        subject="插件",
        predicate="状态",
        object_="x",
        entity_anchors=("插件",),
    )
    store.add(fact)
    other = build_fact(
        statement="插件评审完成",
        sources=(FactSource("s.md", "b2", "h", 0, 5),),
        project_id="p1",
        fact_type=FactType.PLAN,
        attributed_to=AttributedTo.USER,
        subject="插件评审",
        predicate="状态",
        object_="x",
        entity_anchors=("插件",),
    )
    store.add(other)

    assert EdgeGenerator(store).propose_entity_links(
        [store.get(fact.fact_id), store.get(other.fact_id)]
    ) == []


def test_confidence_is_capped_below_certainty(store) -> None:
    """A shared anchor is correlation; only an explicit assertion may claim 1.0."""
    _add(store, "插件计划上线", subject="插件", anchors=("插件", "评审"))
    _add(store, "插件评审完成", subject="插件评审", anchors=("插件", "评审"))

    EdgeGenerator(store).generate()
    row = store.db.connection.execute(
        "SELECT confidence FROM edges WHERE etype = 'same_entity'"
    ).fetchone()
    assert 0.0 < row["confidence"] < 1.0


def test_closer_facts_get_higher_confidence(store) -> None:
    near_a = _add(store, "插件A", subject="a", anchors=("插件",), day="2026-01-01")
    near_b = _add(store, "插件B", subject="b", anchors=("插件",), day="2026-01-02")
    far_b = _add(store, "插件C", subject="c", anchors=("插件",), day="2026-01-08")

    proposals = EdgeGenerator(store).propose_entity_links(
        [store.get(near_a), store.get(near_b), store.get(far_b)]
    )
    by_pair = {(p.src_fact, p.dst_fact): p.confidence for p in proposals}
    assert by_pair[(near_a, near_b)] > by_pair[(near_a, far_b)]


def test_tombstoned_facts_are_not_linked(store) -> None:
    a = _add(store, "插件计划上线", subject="插件", anchors=("插件",))
    _add(store, "插件评审完成", subject="插件评审", anchors=("插件",), day="2026-12-09")
    store.db.connection.execute("UPDATE facts SET visibility = 'tombstoned' WHERE id = ?", (a,))

    assert EdgeGenerator(store).generate().written == 0


# ---------------------------------------------------------------- before edges


def test_before_links_adjacent_facts_on_one_slot(store) -> None:
    a = _add(store, "插件周四上线", subject="插件", predicate="上线时间", object_="周四", day="2026-12-08")
    b = _add(store, "插件改周五上线", subject="插件", predicate="上线时间", object_="周五", day="2026-12-10")

    EdgeGenerator(store).generate()
    assert (a, b, "before") in _edges(store)


def test_before_is_linear_not_quadratic(store) -> None:
    ids = [
        _add(store, f"插件第{i}次变更", subject="插件", predicate="上线时间", object_=f"v{i}",
             day=f"2026-12-{8 + i:02d}")
        for i in range(4)
    ]
    EdgeGenerator(store).generate()
    before = [e for e in _edges(store) if e[2] == "before"]
    # A chain of 4 gives 3 edges, not 6.
    assert len(before) == 3
    assert (ids[0], ids[1], "before") in before
    assert (ids[1], ids[2], "before") in before


def test_same_day_on_one_slot_is_not_ordered(store) -> None:
    """Same day on the same slot is the dedup identity: a merge or a contradiction,
    never a sequence."""
    _add(store, "插件周四上线", subject="插件", predicate="上线时间", object_="周四", day="2026-12-08")
    _add(store, "插件周五上线", subject="插件", predicate="上线时间", object_="周五", day="2026-12-08")

    EdgeGenerator(store).generate()
    assert [e for e in _edges(store) if e[2] == "before"] == []


def test_slotless_facts_are_not_ordered(store) -> None:
    _add(store, "一句没有主语的话", subject="", predicate="", object_="", day="2026-12-08")
    _add(store, "另一句", subject="", predicate="", object_="", day="2026-12-10")

    EdgeGenerator(store).generate()
    assert [e for e in _edges(store) if e[2] == "before"] == []


# -------------------------------------------------------------- generation rules


def test_generation_is_idempotent(store) -> None:
    _add(store, "插件计划上线", subject="插件", anchors=("插件",), predicate="状态")
    _add(store, "插件评审完成", subject="插件评审", anchors=("插件",), day="2026-12-09", predicate="状态二")

    generator = EdgeGenerator(store)
    first = generator.generate()
    second = generator.generate()
    assert first.written > 0
    assert second.written == 0
    assert second.skipped_duplicate == first.written


def test_semantic_edge_types_are_never_generated(store) -> None:
    """supports/refines need judgement. A heuristic pretending to have it would make
    P1 measure the heuristic instead of the feature."""
    from ams.edges import GENERATED_TYPES

    assert "supports" not in GENERATED_TYPES
    assert "refines" not in GENERATED_TYPES
    assert "maps_to" not in GENERATED_TYPES


def test_report_counts_by_type(store) -> None:
    _add(store, "插件计划上线", subject="插件", anchors=("插件",), predicate="p1")
    _add(store, "插件评审完成", subject="插件评审", anchors=("插件",), day="2026-12-09", predicate="p1")
    _add(store, "插件打回重做", subject="插件", anchors=("插件",), day="2026-12-11", predicate="p1")

    report = EdgeGenerator(store).generate()
    assert report.to_dict()["by_type"].get("same_entity", 0) >= 1
    assert report.to_dict()["by_type"].get("before", 0) >= 1
    assert report.proposed == report.written + report.skipped_duplicate


# ------------------------------------------------------------ lifecycle of edges


def test_stale_edges_are_marked_not_deleted(store) -> None:
    a = _add(store, "插件计划上线", subject="插件", anchors=("插件",))
    b = _add(store, "插件评审完成", subject="插件评审", anchors=("插件",), day="2026-12-09")
    EdgeGenerator(store).generate()
    store.db.connection.execute("UPDATE facts SET validity = 'superseded' WHERE id = ?", (a,))

    assert len(stale_edges(store)) >= 1
    assert mark_stale(store) >= 1
    # The edge still exists; the graph stays explainable.
    assert len(_edges(store)) >= 1
    state = store.db.connection.execute("SELECT state FROM edges").fetchone()["state"]
    assert state == "stale"


def test_mark_stale_is_idempotent(store) -> None:
    a = _add(store, "插件计划上线", subject="插件", anchors=("插件",))
    _add(store, "插件评审完成", subject="插件评审", anchors=("插件",), day="2026-12-09")
    EdgeGenerator(store).generate()
    store.db.connection.execute("UPDATE facts SET validity = 'superseded' WHERE id = ?", (a,))

    assert mark_stale(store) >= 1
    assert mark_stale(store) == 0


def test_dangling_edges_are_reported(store) -> None:
    a = _add(store, "插件计划上线", subject="插件", anchors=("插件",))
    b = _add(store, "插件评审完成", subject="插件评审", anchors=("插件",), day="2026-12-09")
    record_edge(store, src_fact=a, dst_fact=b, etype="supports", evidence_ref="missing-block")

    dangling = dangling_edges(store)
    assert len(dangling) == 1
    assert dangling[0]["evidence_ref"] == "missing-block"


def test_pairwise_cap_bounds_degree_not_just_group_size(store) -> None:
    """Capping the anchor's group is not enough: a group of N still yields up to N(N-1)/2
    edges. The per-fact cap is what actually bounds degree."""
    from ams.edges import ENTITY_PAIRWISE_CAP

    hub = _add(store, "热点事实", subject="hub", anchors=("热点",), day="2026-12-01")
    for index in range(20):
        _add(store, f"分支{index}", subject=f"b{index}", anchors=("热点",), day="2026-12-02")

    EdgeGenerator(store).generate()
    rows = store.db.connection.execute(
        "SELECT src_fact, dst_fact FROM edges WHERE etype = 'same_entity'"
    ).fetchall()
    degree: dict[str, int] = {}
    for row in rows:
        for endpoint in (row["src_fact"], row["dst_fact"]):
            degree[endpoint] = degree.get(endpoint, 0) + 1

    assert degree, "expected some entity edges"
    assert max(degree.values()) <= ENTITY_PAIRWISE_CAP


def test_pairwise_cap_is_configurable(store) -> None:
    _add(store, "甲", subject="a", anchors=("x",), day="2026-12-01")
    for index in range(10):
        _add(store, f"乙{index}", subject=f"b{index}", anchors=("x",), day="2026-12-02")

    EdgeGenerator(store, pairwise_cap=1).generate()
    rows = store.db.connection.execute(
        "SELECT src_fact, dst_fact FROM edges WHERE etype = 'same_entity'"
    ).fetchall()
    degree: dict[str, int] = {}
    for row in rows:
        for endpoint in (row["src_fact"], row["dst_fact"]):
            degree[endpoint] = degree.get(endpoint, 0) + 1
    assert max(degree.values()) <= 1


def test_min_overlap_default_stays_at_one(store) -> None:
    """Raising it looks like a free density win and is not: on the only corpus to hand
    every fact's anchors are exactly its (subject, object) pair, so overlap >= 2 means
    'identical slot' — the dedup key. See the module comment."""
    from ams.edges import ENTITY_LINK_MIN_OVERLAP

    assert ENTITY_LINK_MIN_OVERLAP == 1


def test_generated_edges_are_never_dangling(store) -> None:
    _add(store, "插件计划上线", subject="插件", anchors=("插件",), predicate="p")
    _add(store, "插件评审完成", subject="插件评审", anchors=("插件",), day="2026-12-09", predicate="p")
    EdgeGenerator(store).generate()

    assert dangling_edges(store) == []


# ------------------------------------------------------------- determinism (P3)


def _edge_statements(specs) -> list[tuple[str, str, str]]:
    """Generate a graph over ``specs`` in the given order and report it by statement.

    Statements rather than fact ids, because the ids carry a random uuid: comparing them
    would report "different" for two runs that chose the same edges.
    """
    database = Database.in_memory()
    database.migrate()
    other = FactStore(database)
    try:
        for spec in specs:
            _add(other, **spec)
        EdgeGenerator(other).generate()
        rows = database.connection.execute(
            "SELECT a.statement AS src, b.statement AS dst, e.etype AS etype FROM edges e"
            " JOIN facts a ON a.id = e.src_fact JOIN facts b ON b.id = e.dst_fact"
        ).fetchall()
        return sorted((row["src"], row["dst"], row["etype"]) for row in rows)
    finally:
        database.close()


def _hub_specs() -> list[dict[str, object]]:
    """More facts on one anchor than the hub cap, plus a second anchor on a subset.

    Both mechanisms have to be exercised: ``_closest`` only fires past the hub cap, and
    the per-fact cap only competes across anchors when facts carry several.
    """
    specs: list[dict[str, object]] = []
    for index in range(16):
        specs.append(
            {
                "statement": f"热点进展{index}",
                "subject": f"热点分支{index}",
                "anchors": ("热点", "beta" if index % 3 == 0 else "热点"),
                "day": f"2026-12-{8 + index % 5:02d}",
            }
        )
    return specs


def test_edge_generation_does_not_depend_on_insertion_order() -> None:
    """A cap that depends on visit order is not a cap, it is a coin flip.

    Two runs over the synthetic corpus produced 654 and 657 ``same_entity`` edges: the
    per-fact cap admitted whichever pairs happened to be discovered first, and discovery
    order followed the row order of the fact query. Repair cannot be idempotent on top of
    a generator that is not reproducible, so P3 starts here.
    """
    specs = _hub_specs()
    assert _edge_statements(specs) == _edge_statements(list(reversed(specs)))


def test_edge_generation_is_repeatable_within_one_store(store) -> None:
    for spec in _hub_specs():
        _add(store, **spec)
    first = EdgeGenerator(store).generate()
    second = EdgeGenerator(store).generate()
    assert first.written > 0
    assert second.written == 0
    assert second.skipped_duplicate == second.proposed


# ------------------------------------------------------- expansion integration


def test_generated_entity_edge_makes_expansion_work(store) -> None:
    """The point of the generator: an edge it creates must actually reach the retriever."""
    from ams.retrieve import Retriever

    indexer = Indexer(store)
    target = _add(store, "插件计划周四上线", subject="插件", anchors=("插件",), predicate="上线时间")
    neighbour = _add(
        store, "发布窗口需要审批", subject="发布窗口", anchors=("插件",), day="2026-12-10",
        predicate="需审批",
    )
    EdgeGenerator(store).generate()
    indexer.repair()

    retriever = Retriever(store, indexer=indexer)
    deep = retriever.search("插件", project_id="p1", depth=1)
    ids = [hit.fact_id for hit in deep.hits]
    assert target in ids
    assert neighbour in ids