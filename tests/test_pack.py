"""Packing: the last stage of L5, where retrieval becomes something a reader can see.

This is the stage that decides what a model is allowed to see, so the tests are about limits
and about the two things that must never be crowded out: a citation that cannot be resolved,
and a disagreement that did not fit.
"""

from __future__ import annotations

import pytest

from ams.edges import EdgeGenerator
from ams.index import Indexer
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.pack import (
    DEFAULT_NODE_BUDGET,
    DEFAULT_TOKEN_BUDGET,
    NOTICE_TOKENS,
    PackedState,
    attribution_note,
    pack,
)
from ams.retrieve import Retriever
from ams.storage.db import Database
from ams.store import FactStore, build_fact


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
    block_id: str | None = None,
) -> str:
    block = block_id or f"b{abs(hash(statement)) % 10**8}"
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


def _search(store: FactStore, query: str, *, limit: int = 10):
    indexer = Indexer(store)
    indexer.repair()
    return Retriever(store, indexer).search(query, "p1", limit=limit)


# --------------------------------------------------------------------- budget


def test_every_item_carries_a_citation(store: FactStore) -> None:
    """A fact without resolvable evidence has no business in a context."""
    _add(store, "插件周四上线")
    context = pack(store, _search(store, "插件"))

    assert context.items
    for item in context.items:
        assert item.fact_id in item.citation
        assert "@" in item.citation, "the citation must name the file and block"


def test_the_token_budget_is_a_hard_stop(store: FactStore) -> None:
    for index in range(20):
        _add(store, f"插件第{index}次进展汇报内容很长" * 3, object_=f"o{index}")
    result = _search(store, "插件", limit=20)

    context = pack(store, result, token_budget=120)

    assert context.tokens <= 120
    assert context.dropped_facts > 0
    assert context.dropped_for in {"tokens", "budget"}


def test_the_node_budget_is_a_hard_stop(store: FactStore) -> None:
    for index in range(20):
        _add(store, f"插件第{index}次进展", object_=f"o{index}")
    result = _search(store, "插件", limit=20)

    context = pack(store, result, node_budget=3)
    assert len([item for item in context.items if item.state is PackedState.FACT]) <= 3


def test_a_zero_budget_packs_nothing_and_says_why(store: FactStore) -> None:
    _add(store, "插件周四上线")
    result = _search(store, "插件")

    context = pack(store, result, token_budget=0)
    assert context.items == []
    assert context.dropped_for == "budget"
    assert context.dropped_facts == len(result.hits)


def test_default_budgets_are_the_ones_the_design_states() -> None:
    """§10 fixes 2000 tokens and 50 nodes; a silent change here changes every answer."""
    assert DEFAULT_TOKEN_BUDGET == 2000
    assert DEFAULT_NODE_BUDGET == 50


# ------------------------------------------------------- what must not be lost


def test_a_tombstone_is_a_notice_not_content(store: FactStore) -> None:
    fact_id = _add(store, "插件周四上线", block_id="b-gone")
    store.db.connection.execute(
        "UPDATE facts SET visibility = 'tombstoned' WHERE id = ?", (fact_id,)
    ).connection.commit()

    context = pack(store, _search(store, "插件"))

    tombstoned = [item for item in context.items if item.state is PackedState.TOMBSTONE]
    assert tombstoned
    assert "已删除" in tombstoned[0].citation
    assert fact_id not in context.fact_ids


def test_an_unresolvable_citation_is_reported_not_dropped(store: FactStore) -> None:
    """Silently omitting it would make the answer look complete."""
    fact_id = _add(store, "插件周四上线")
    store.db.connection.execute("DELETE FROM fact_sources WHERE fact_id = ?", (fact_id,))
    store.db.connection.commit()

    context = pack(store, _search(store, "插件"))
    assert any(item.fact_id == fact_id for item in context.items)
    assert fact_id not in context.fact_ids


def test_a_disagreement_is_reserved_a_slice_of_the_budget(store: FactStore) -> None:
    """An answer whose caveat did not fit is worse than a shorter answer.

    The reserve is what makes this hold: appending notices after the facts had spent the
    budget made ``tokens`` exceed the hard stop, and a budget that can be overrun is not a
    budget. So the slice is taken off the top.
    """
    _add(store, "插件周四上线", object_="周四")
    store.add(
        build_fact(
            statement="插件周五上线",
            sources=(
                FactSource(
                    file_path="sessions/s1.md",
                    block_id="b-two",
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
    for index in range(10):
        _add(store, f"插件进展{index}", object_=f"o{index}")
    result = _search(store, "插件", limit=12)
    assert result.contradictions

    context = pack(store, result, token_budget=60, node_budget=50)
    states = [item.state for item in context.items]

    assert PackedState.CONTRADICTION in states, "the caveat must survive a tight budget"
    assert PackedState.FACT in states, "the reserve must not starve the content entirely"
    assert context.tokens <= 60, "and the hard stop still holds"


def test_contradiction_items_say_they_are_unresolved(store: FactStore) -> None:
    _add(store, "插件周四上线", object_="周四")
    store.add(
        build_fact(
            statement="插件周五上线",
            sources=(
                FactSource(
                    file_path="sessions/s1.md",
                    block_id="b-three",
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
    context = pack(store, _search(store, "插件"))
    citations = [item.citation for item in context.items if item.state is PackedState.CONTRADICTION]
    assert citations
    assert all("未裁决" in citation for citation in citations)


# -------------------------------------------------------------------- output


def test_render_is_one_line_per_item(store: FactStore) -> None:
    for index in range(3):
        _add(store, f"插件进展{index}", object_=f"o{index}")
    context = pack(store, _search(store, "插件"))
    assert len(context.render().splitlines()) == len(context.items)


def test_as_dict_reports_what_was_dropped(store: FactStore) -> None:
    for index in range(10):
        _add(store, f"插件进展{index}" * 4, object_=f"o{index}")
    context = pack(store, _search(store, "插件", limit=10), token_budget=80)
    payload = context.as_dict()
    assert payload["dropped_facts"] > 0
    assert payload["tokens"] <= 80
    assert "states" in payload


def test_attribution_is_labelled_in_the_context(store: FactStore) -> None:
    """An agent's inference must never read as a user's assertion (G6).

    Tested through ``pack`` rather than on ``attribution_note`` alone: a helper that is
    correct and never called is the failure this test exists to catch.
    """
    user_fact = _add(store, "插件周四上线", attribution=AttributedTo.USER)
    agent_fact = _add(
        store,
        "插件大概周五上线",
        object_="周五",
        day="2026-12-09",
        attribution=AttributedTo.AGENT,
    )

    context = pack(store, _search(store, "插件", limit=10))
    citations = {item.fact_id: item.citation for item in context.items if item.state is PackedState.FACT}

    assert "用户" in citations[user_fact]
    assert "Agent 推断" in citations[agent_fact]
    assert attribution_note(store.get(agent_fact)) == "Agent 推断"


def test_expansion_marks_where_a_fact_came_from(store: FactStore) -> None:
    anchor = _add(store, "插件周四上线", subject="插件", object_="周四")
    neighbour = _add(store, "插件评审完成", subject="插件", object_="评审", day="2026-12-09")
    EdgeGenerator(store).generate()

    result = _search(store, "插件周四上线", limit=5)
    context = pack(store, result)
    expanded = [item for item in context.items if item.expanded_from]
    assert all(item.expanded_from in {anchor, neighbour} for item in expanded)
