"""Contradiction co-presentation: invariant 5's second half.

The first half — a contradiction is recorded and never resolved — was already enforced by a
NULL ``resolution`` column. The second half is that it is *surfaced*: a reader who retrieves
one side must be able to see the other, or the system silently picks a winner by returning
whichever fact ranked higher. These tests pin both halves.
"""

from __future__ import annotations

import pytest

from ams.consistency import audit
from ams.edges import EdgeGenerator
from ams.index import Indexer
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.retrieve import CONTRADICTION_NOTICES, Retriever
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
    subject: str = "插件",
    object_: str = "周四",
    day: str = "2026-12-08",
    project_id: str = "p1",
    attribution: AttributedTo = AttributedTo.USER,
) -> str:
    block = f"b{abs(hash(statement)) % 10**8}"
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
        project_id=project_id,
        fact_type=FactType.PLAN,
        attributed_to=attribution,
        subject=subject,
        predicate="上线",
        object_=object_,
        valid_from=day,
    )
    return store.add(fact).fact.fact_id


def _retriever(store: FactStore) -> Retriever:
    indexer = Indexer(store)
    indexer.repair()
    return Retriever(store, indexer)


def _contradicting_pair(store: FactStore) -> tuple[str, str]:
    """Two facts the store itself records as disagreeing (same slot, different object)."""
    first = _add(store, "插件周四上线", object_="周四")
    result = store.add(
        build_fact(
            statement="插件周五上线",
            sources=(
                FactSource(
                    file_path="sessions/s1.md",
                    block_id="b-second",
                    block_hash="h",
                    char_start=0,
                    char_end=6,
                ),
            ),
            project_id="p1",
            fact_type=FactType.PLAN,
            attributed_to=AttributedTo.USER,
            subject="插件",
            predicate="上线",
            object_="周五",
            valid_from="2026-12-08",
        )
    )
    assert result.contradiction_with, "the fixture must actually be a contradiction"
    return first, result.fact.fact_id


# ------------------------------------------------------------------ the promise


def test_a_contradiction_travels_with_the_answer(store: FactStore) -> None:
    first, second = _contradicting_pair(store)

    result = _retriever(store).search("插件", "p1")

    assert result.contradictions, "a retrieved fact with a live disagreement must surface it"
    pair = result.contradictions[0]
    assert {pair.fact_id, pair.other_id} == {first, second}
    assert pair.statement and pair.other_statement


def test_the_disagreeing_fact_need_not_itself_be_retrieved(store: FactStore) -> None:
    """The other side is included even when ranking would never have returned it.

    A fact that disagrees with the answer is exactly the fact the reader needs, and ranking
    has no way to know that — which is why the notice is read after pruning, from the edge,
    and not by hoping both sides match the query.
    """
    first, second = _contradicting_pair(store)
    # Make the second fact impossible to reach lexically.
    store.db.connection.execute(
        "UPDATE facts SET statement = '完全无关的另一句话' WHERE id = ?", (second,)
    ).connection.commit()

    result = _retriever(store).search("插件周四上线", "p1")
    returned = {hit.fact_id for hit in result.hits}
    assert first in returned
    assert second not in returned, "the other side must not be pulled in as a hit"
    assert any(pair.other_id == second for pair in result.contradictions)


def test_nothing_is_resolved(store: FactStore) -> None:
    """The type cannot express a winner, so no caller can pick one by accident."""
    _contradicting_pair(store)
    result = _retriever(store).search("插件", "p1")

    row = store.db.connection.execute(
        "SELECT resolution FROM edges WHERE etype = 'contradicts'"
    ).fetchone()
    assert row["resolution"] is None
    for pair in result.contradictions:
        assert not hasattr(pair, "preferred")
        assert set(pair.as_dict()) == {"fact_id", "other_id", "statement", "other_statement"}


def test_a_cleared_contradiction_stops_being_reported(store: FactStore) -> None:
    """An operator resolving the disagreement retires the edge; the notice follows."""
    first, _ = _contradicting_pair(store)
    assert _retriever(store).search("插件", "p1").contradictions

    store.db.connection.execute("UPDATE edges SET state = 'retired' WHERE etype = 'contradicts'")
    store.db.connection.commit()

    assert _retriever(store).search("插件", "p1").contradictions == ()


def test_a_tombstoned_counterpart_is_not_quoted(store: FactStore) -> None:
    """Showing the text of a deleted fact would undo the deletion."""
    first, second = _contradicting_pair(store)
    store.db.connection.execute(
        "UPDATE facts SET visibility = 'tombstoned' WHERE id = ?", (second,)
    ).connection.commit()

    result = _retriever(store).search("插件周四上线", "p1")
    assert all(pair.other_id != second for pair in result.contradictions)


def test_notices_are_capped(store: FactStore) -> None:
    anchor = _add(store, "插件周四上线", object_="周四")
    for index in range(CONTRADICTION_NOTICES + 4):
        other = _add(
            store, f"插件第{index}个说法", object_=f"周{index}", subject="插件"
        )
        record_edge(
            store, src_fact=anchor, dst_fact=other, etype="contradicts", evidence_ref="b"
        )

    result = _retriever(store).search("插件周四上线", "p1")
    assert len(result.contradictions) <= CONTRADICTION_NOTICES


def test_contradictions_are_undirected(store: FactStore) -> None:
    """A disagreement has no orientation; either endpoint must find the other."""
    first, second = _contradicting_pair(store)
    edge = store.db.connection.execute(
        "SELECT src_fact, dst_fact FROM edges WHERE etype = 'contradicts'"
    ).fetchone()
    # Query from whichever side the edge points *away* from.
    from_other = _retriever(store).search("插件周五上线", "p1")
    assert from_other.contradictions
    assert any(
        {pair.fact_id, pair.other_id} == {edge["src_fact"], edge["dst_fact"]}
        for pair in from_other.contradictions
    )


def test_presentation_does_not_change_the_consistency_metrics(store: FactStore) -> None:
    """Surfacing a contradiction is a read-path decision, not a state change."""
    _contradicting_pair(store)
    before = audit(store).as_dict()
    _retriever(store).search("插件", "p1")
    after = audit(store).as_dict()
    assert before == after


# --------------------------------------------------- cross-project authorisation


def _cross_project_edge(store: FactStore) -> tuple[str, str]:
    """A foreign fact that is *only* reachable through the cross-project edge.

    The statements share no bigram on purpose. Lexical recall is an OR over the query's
    bigrams, so a "different" statement that still shares 项目 would come back through the FTS
    path and the test would say nothing about whether expansion walked the edge.
    """
    mine = _add(store, "甲项目的插件方案", project_id="p1", subject="插件方案")
    theirs = _add(store, "毫无关联内容", project_id="p2", subject="无关主题")
    record_edge(
        store, src_fact=mine, dst_fact=theirs, etype="maps_to", evidence_ref="b-maps"
    )
    return mine, theirs


def test_maps_to_is_not_walked_by_default(store: FactStore) -> None:
    """§8: the only cross-project edge type is off unless someone asks for it by name."""
    mine, theirs = _cross_project_edge(store)

    result = _retriever(store).search("甲项目的插件方案", None, depth=1, expand=5)
    assert theirs not in {hit.fact_id for hit in result.hits}


def test_authorising_cross_project_edges_requires_dropping_the_fence(store: FactStore) -> None:
    """Two separate decisions, and both have to be made.

    ``cross_project`` admits the edge type; the project fence still filters the neighbour.
    That is deliberate: an operator who authorises a cross-project *link* has not thereby
    authorised a cross-project *result*, and conflating the two is how a fence becomes
    advisory.
    """
    mine, theirs = _cross_project_edge(store)

    fenced = _retriever(store).search("甲项目的插件方案", "p1", depth=1, expand=5, cross_project=True)
    assert theirs not in {hit.fact_id for hit in fenced.hits}

    unfenced = _retriever(store).search(
        "甲项目的插件方案", None, depth=1, expand=5, cross_project=True
    )
    assert theirs in {hit.fact_id for hit in unfenced.hits}


def test_cross_project_default_is_false() -> None:
    """The default is the safe direction, and it is pinned so a refactor cannot flip it."""
    import inspect

    signature = inspect.signature(Retriever.search)
    assert signature.parameters["cross_project"].default is False
