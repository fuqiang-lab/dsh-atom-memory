"""Edge audit tests.

The audit's whole value is that it needs no relevance judgement, so what has to be
pinned is that it does not invent one: it must count a contradiction joined by an
*equivalence* edge as an error, and must not count a ``contradicts`` edge as an error
for connecting the very pair it exists to describe.
"""

from __future__ import annotations

import pytest

from ams.edgeaudit import EQUIVALENCE_TYPES, audit_edges
from ams.edges import EdgeGenerator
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
) -> str:
    fact = build_fact(
        statement=statement,
        sources=(
            FactSource(
                file_path="sessions/s1.md",
                block_id=f"b-{abs(hash(statement)) % 10**8}",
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


# ------------------------------------------------------------- verdict semantics


def test_equivalence_over_a_labelled_contradiction_is_an_error(store) -> None:
    a = _add(store, "插件周四上线", subject="插件", predicate="上线时间", object_="周四")
    b = _add(store, "插件周五上线", subject="插件", predicate="上线时间", object_="周五")
    record_edge(store, src_fact=a, dst_fact=b, etype="same_entity", evidence_ref="b-x")

    report = audit_edges(store, forbidden_pairs=[(a, b)])
    assert report.wrong_pair == 1
    assert report.precision == 0.0


def test_contradicts_edge_over_a_labelled_pair_is_not_an_error(store) -> None:
    """A ``contradicts`` edge connecting a contradicting pair is the intended result.
    Counting it as wrong was the audit's own first bug: it reported 55 errors where
    most were correct behaviour."""
    a = _add(store, "插件周四上线", subject="插件", predicate="上线时间", object_="周四")
    b = _add(store, "插件周五上线", subject="插件", predicate="上线时间", object_="周五")
    record_edge(store, src_fact=a, dst_fact=b, etype="contradicts", evidence_ref="b-x")

    report = audit_edges(store, forbidden_pairs=[(a, b)])
    assert report.wrong_pair == 0
    assert report.precision == 1.0


def test_contradicts_is_not_an_equivalence_type() -> None:
    assert "contradicts" not in EQUIVALENCE_TYPES
    assert "supersedes" not in EQUIVALENCE_TYPES
    assert "same_entity" in EQUIVALENCE_TYPES


def test_undecidable_edges_do_not_move_precision(store) -> None:
    """Edges with no label are excluded, not counted as correct. Counting them as
    correct would let a graph of unlabelled guesses report perfect precision."""
    a = _add(store, "甲", subject="a", anchors=("x",))
    b = _add(store, "乙", subject="b", anchors=("x",))
    record_edge(store, src_fact=a, dst_fact=b, etype="same_entity", evidence_ref="b-x")

    report = audit_edges(store, forbidden_pairs=[])
    assert report.checked_against_labels == 0
    assert report.precision == 1.0


# ---------------------------------------------------------------- direction


def test_before_pointing_backwards_is_an_error(store) -> None:
    later = _add(store, "插件之后", subject="插件", day="2026-12-20")
    earlier = _add(store, "插件之前", subject="插件", day="2026-12-01")
    record_edge(store, src_fact=later, dst_fact=earlier, etype="before", evidence_ref="b-x")

    report = audit_edges(store)
    assert report.wrong_direction == 1


def test_before_pointing_forwards_is_correct(store) -> None:
    earlier = _add(store, "插件之前", subject="插件", day="2026-12-01")
    later = _add(store, "插件之后", subject="插件", day="2026-12-20")
    record_edge(store, src_fact=earlier, dst_fact=later, etype="before", evidence_ref="b-x")

    assert audit_edges(store).wrong_direction == 0


def test_undated_before_edge_is_not_judged(store) -> None:
    a = build_fact(
        statement="甲",
        sources=(FactSource("s.md", "b1", "h", 0, 1),),
        project_id="p1",
        fact_type=FactType.PLAN,
        attributed_to=AttributedTo.USER,
        subject="a",
        predicate="s",
        object_="x",
    )
    b = build_fact(
        statement="乙",
        sources=(FactSource("s.md", "b2", "h", 0, 1),),
        project_id="p1",
        fact_type=FactType.PLAN,
        attributed_to=AttributedTo.USER,
        subject="b",
        predicate="s",
        object_="x",
    )
    fa = store.add(a).fact.fact_id
    fb = store.add(b).fact.fact_id
    record_edge(store, src_fact=fa, dst_fact=fb, etype="before", evidence_ref="b1")

    assert audit_edges(store).wrong_direction == 0


# ------------------------------------------------------------------ fan-out


def test_fan_out_is_reported(store) -> None:
    hub = _add(store, "热点事实", subject="hub", anchors=("热点",), day="2026-12-01")
    for index in range(5):
        other = _add(store, f"分支{index}", subject=f"b{index}", day="2026-12-02")
        record_edge(store, src_fact=hub, dst_fact=other, etype="same_entity", evidence_ref="b-x")

    report = audit_edges(store)
    assert report.max_degree == 5


def test_report_round_trips(store, tmp_path) -> None:
    import json

    _add(store, "甲", subject="a", anchors=("x",))
    path = audit_edges(store).write(tmp_path / "audit.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "precision" in payload
    assert "mean_degree" in payload


# ------------------------------------------------------- generator integration


def test_generated_edges_never_link_a_contradicting_pair(store) -> None:
    """90% of the generator's errors on the synthetic corpus were this one case."""
    a = _add(store, "插件周四上线", subject="插件", predicate="上线时间", object_="周四", anchors=("插件",))
    b = _add(
        store, "插件周五上线", subject="插件", predicate="上线时间", object_="周五",
        anchors=("插件",), day="2026-12-08",
    )
    # The store's contradiction detector fires on the same-slot/different-object pair.
    assert store.db.connection.execute(
        "SELECT COUNT(*) FROM edges WHERE etype = 'contradicts'"
    ).fetchone()[0] >= 1

    EdgeGenerator(store).generate()
    linked = store.db.connection.execute(
        "SELECT COUNT(*) FROM edges WHERE etype = 'same_entity'"
    ).fetchone()[0]
    assert linked == 0


def test_audit_passes_on_a_clean_generated_graph(store) -> None:
    a = _add(store, "插件计划上线", subject="插件", anchors=("插件",), predicate="p1")
    b = _add(store, "插件评审完成", subject="插件评审", anchors=("插件",), day="2026-12-09", predicate="p2")
    EdgeGenerator(store).generate()

    # These two share an anchor but not a slot, so they are legitimately linked: there
    # is no label saying they contradict. The audit must not invent one.
    report = audit_edges(store)
    assert report.wrong_pair == 0
    assert report.wrong_direction == 0
    assert report.edges >= 1