"""Coverage declaration and reranking (§5): what the reader is told about the omission.

Two failure modes, both invisible from outside: a context that silently omits half the
candidates reads the same as a complete one, and a rerank stage that reorders by nothing at
all still looks like it is doing work.
"""

from __future__ import annotations

import pytest

from ams.models.fact import FactSource, FactType
from ams import pack
from ams.index import Indexer
from ams.retrieve import (
    EXPANDED_PENALTY,
    RERANK_POOL,
    SUPERSEDED_PENALTY,
    RetrievalBudget,
    Retriever,
    parse_time_window,
)
from ams.storage.db import Database
from ams.store import FactStore, build_fact

DAY = "2026-12-08"


@pytest.fixture()
def store() -> FactStore:
    database = Database.in_memory()
    database.migrate()
    return FactStore(database)


def _retriever(store: FactStore) -> Retriever:
    """A retriever over a freshly repaired index.

    The index is derived, so a fact written straight into the store is not searchable until
    ``repair`` runs — and every test here adds its facts after the store exists. Calling this
    *after* the data is written is what keeps the tests measuring the retriever instead of an
    empty index; a fixture that repaired at creation would make each test silently search
    nothing and report `"no hits"` as if that were the behaviour under test.
    """
    indexer = Indexer(store)
    indexer.repair()
    return Retriever(store, indexer=indexer, budget=RetrievalBudget(depth=0))


def _add(
    store: FactStore,
    statement: str,
    *,
    subject: str,
    day: str = DAY,
    object_: str | None = None,
    validity: str | None = None,
    valid_to: str | None = None,
) -> str:
    fact = build_fact(
        statement=statement,
        sources=(
            FactSource(file_path="s.md", block_id=f"b-{subject}", block_hash="h",
                       char_start=0, char_end=max(1, len(statement))),
        ),
        project_id="p1",
        fact_type=FactType.PLAN,
        subject=subject,
        predicate="计划",
        object_=object_ or statement,
        valid_from=day,
    )
    fact_id = store.add(fact).fact.fact_id
    if validity is not None:
        store.db.connection.execute(
            "UPDATE facts SET validity = ? WHERE id = ?", (validity, fact_id)
        )
    if valid_to is not None:
        store.db.connection.execute(
            "UPDATE facts SET valid_to = ? WHERE id = ?", (valid_to, fact_id)
        )
    return fact_id


# ------------------------------------------------------------- coverage line


def test_a_complete_answer_has_no_coverage_line(store: FactStore) -> None:
    """Nothing was withheld, so there is nothing to declare. A footer on a quiet answer is
    noise, and noise is what trains a reader to ignore the footer that matters."""
    _add(store, "插件计划周四上线", subject="插件")
    result = _retriever(store).search("插件上线", project_id="p1", limit=5, depth=0)
    context = pack.pack(store, result, token_budget=400, node_budget=8)
    assert context.coverage_line() == ""
    assert "覆盖度" not in context.render()


def test_an_incomplete_answer_declares_what_it_withheld(store: FactStore) -> None:
    _add(store, "插件计划周四上线", subject="插件")
    _add(store, "插件计划周四晚上线", subject="插件2")
    result = _retriever(store).search("插件上线", project_id="p1", limit=1, depth=0)
    context = pack.pack(store, result, token_budget=400, node_budget=8)

    line = context.coverage_line()
    assert line
    assert "覆盖度" in line
    assert "覆盖度" in context.render()


def test_the_declaration_names_the_reason(store: FactStore) -> None:
    """ "budget" and "expired" mean different things to whoever reads the answer.

    Both cases matter and they are produced differently: a token budget cuts inside the
    packer (``dropped_facts``), a retrieval limit cuts before packing (``coverage.dropped``).
    A footer that only knew about one of them would be quiet about the other.
    """
    _add(store, "插件计划周四上线", subject="插件")
    _add(store, "插件计划周四晚上线", subject="插件2")

    tight = _retriever(store).search("插件上线", project_id="p1", limit=1, depth=0)
    assert "预算截断" in pack.pack(store, tight, token_budget=400, node_budget=8).coverage_line()

    squeezed = _retriever(store).search("插件上线", project_id="p1", limit=5, depth=0)
    line = pack.pack(store, squeezed, token_budget=1, node_budget=8).coverage_line()
    assert "预算截断" in line


def test_the_declaration_distinguishes_expiry_from_budget(store: FactStore) -> None:
    """A reader acting on "expired" and on "out of budget" does different things next."""
    _add(store, "插件计划周四上线", subject="插件")
    _add(store, "插件计划周五上线", subject="插件2", valid_to="2020-01-01T00:00:00Z")
    result = _retriever(store).search("插件上线", project_id="p1", limit=5, depth=0)
    assert {item.reason for item in result.dropped} == {"expired"}
    line = pack.pack(store, result, token_budget=400, node_budget=8).coverage_line()
    assert "已过期" in line
    assert "预算截断" not in line


# ------------------------------------------------------------------- rerank


def test_freshness_beats_staleness_at_equal_fusion(store: FactStore) -> None:
    """§5's 时效衰减: two equally relevant facts are not equally useful."""
    stale = _add(store, "部署窗口在周四", subject="部署", day="2025-01-01")
    fresh = _add(store, "部署窗口在周五", subject="部署2", day="2026-12-07")
    result = _retriever(store).search("部署窗口", project_id="p1", limit=5, depth=0)

    ids = [hit.fact_id for hit in result.hits]
    assert ids.index(fresh) < ids.index(stale)
    assert result.reranked == 2


def test_confidence_breaks_a_fusion_tie(store: FactStore) -> None:
    low = _add(store, "参数格式为 json", subject="参数")
    high = _add(store, "参数格式为 yaml", subject="参数2")
    store.db.connection.execute("UPDATE facts SET confidence = 0.2 WHERE id = ?", (low,))
    store.db.connection.execute("UPDATE facts SET confidence = 0.9 WHERE id = ?", (high,))

    result = _retriever(store).search("参数格式", project_id="p1", limit=5, depth=0)
    ids = [hit.fact_id for hit in result.hits]
    assert ids.index(high) < ids.index(low)


def test_rerank_never_adds_or_removes_a_hit(store: FactStore) -> None:
    """Rerank decides *order*; pruning already decided *membership*."""
    for index in range(6):
        _add(store, f"插件计划上线第{index}步", subject=f"插件{index}")
    result = _retriever(store).search("插件计划上线", project_id="p1", limit=3, depth=0)

    assert len(result.hits) == 3
    assert result.reranked == 3
    assert [hit.rank for hit in result.hits] == [1, 2, 3]


def test_the_pool_is_bounded(store: FactStore) -> None:
    """The pool is what makes this a *tier*: past it, order is fusion order."""
    for index in range(RERANK_POOL + 5):
        _add(store, f"插件计划上线第{index}步", subject=f"插件{index}")
    result = _retriever(store).search(
        "插件计划上线", project_id="p1", limit=RERANK_POOL + 5, depth=0
    )
    assert result.reranked == RERANK_POOL


def test_a_failing_reranker_does_not_fail_the_query(store: FactStore) -> None:
    """A model is an optimisation. A query without one still has an answer."""
    _add(store, "插件计划周四上线", subject="插件")

    def boom(query, facts):
        raise RuntimeError("model is down")

    indexer = Indexer(store)
    indexer.repair()
    retriever = Retriever(
        store, indexer=indexer, reranker=boom, budget=RetrievalBudget(depth=0)
    )
    assert retriever.search("插件上线", project_id="p1", limit=5, depth=0).hits


def test_an_injected_reranker_is_normalised(store: FactStore) -> None:
    """Logits instead of probabilities must not outvote the other terms by magnitude."""
    weak = _add(store, "插件计划周四上线", subject="插件")
    strong = _add(store, "插件计划周五上线", subject="插件2")

    indexer = Indexer(store)
    indexer.repair()
    retriever = Retriever(
        store,
        indexer=indexer,
        reranker=lambda query, facts: {weak: -500.0, strong: 500.0},
        budget=RetrievalBudget(depth=0),
    )
    result = retriever.search("插件上线", project_id="p1", limit=5, depth=0)
    assert result.hits[0].fact_id == strong


def test_superseded_history_stays_below_live_facts(store: FactStore) -> None:
    """The demotion must survive reranking, which rebuilds the score from ``fused``."""
    old = _add(store, "插件计划周四上线", subject="插件", validity="superseded")
    new = _add(store, "插件计划周四上线", subject="插件2")
    result = _retriever(store).search(
        "插件上线", project_id="p1", limit=5, depth=0, include_superseded=True
    )
    ids = [hit.fact_id for hit in result.hits]
    assert ids.index(new) < ids.index(old)
    assert SUPERSEDED_PENALTY < 1.0


def test_an_expanded_neighbour_is_penalised_but_kept(store: FactStore) -> None:
    """Never excluded, just not allowed to outbid the fact that matched."""
    from ams.store import record_edge

    seed = _add(store, "调度器改用 grpc", subject="调度器")
    neighbour = _add(store, "proto 定义需要评审", subject="proto")
    record_edge(store, src_fact=seed, dst_fact=neighbour, etype="depends_on")

    indexer = Indexer(store)
    indexer.repair()
    retriever = Retriever(store, indexer=indexer, budget=RetrievalBudget(depth=1))
    result = retriever.search("调度器", project_id="p1", limit=5)
    ids = [hit.fact_id for hit in result.hits]
    assert neighbour in ids
    assert ids.index(seed) < ids.index(neighbour)
    assert EXPANDED_PENALTY < 1.0


# -------------------------------------------------------------- time window


def test_a_temporal_query_opens_the_time_path(store: FactStore) -> None:
    _add(store, "部署窗口在周四", subject="部署", day="2026-12-07")
    result = _retriever(store).search("最近改过什么", project_id="p1", limit=5, depth=0)
    assert "time" in result.path_sizes


def test_a_timeless_query_does_not(store: FactStore) -> None:
    """A time-ordered list is not evidence of relevance for "插件怎么配置"."""
    _add(store, "插件计划周四上线", subject="插件")
    result = _retriever(store).search("插件怎么配置", project_id="p1", limit=5, depth=0)
    assert "time" not in result.path_sizes


def test_the_time_path_can_be_switched_off(store: FactStore) -> None:
    _add(store, "部署窗口在周四", subject="部署", day="2026-12-07")
    result = _retriever(store).search(
        "最近改过什么", project_id="p1", limit=5, depth=0, use_time=False
    )
    assert "time" not in result.path_sizes


NOW = "2026-12-08T09:00:00Z"


@pytest.mark.parametrize(
    "query",
    ["上周改了什么", "昨天讨论了什么", "最近上线了什么", "今天改动了什么"],
)
def test_the_temporal_phrases_that_are_recognised(query: str) -> None:
    window = parse_time_window(query, now=NOW)
    assert window is not None
    start, end = window
    # The window is a plain ISO pair so SQL can compare ``valid_from`` prefixes directly.
    assert start <= end
    assert len(start) == 10


def test_a_plain_question_yields_no_window() -> None:
    """The failure mode of an over-eager time path is "ordered by date", which looks
    plausible and is wrong. Returning ``None`` is the safe answer."""
    assert parse_time_window("插件怎么配置", now=NOW) is None


def test_a_blank_query_yields_no_window() -> None:
    assert parse_time_window("   ", now=NOW) is None


# ------------------------------------------------------------ depth/budget


def test_depth_defaults_to_the_budget_not_to_a_second_constant(store: FactStore) -> None:
    """``Config.diffusion_max_depth`` reaches the query path, or the knob is a lie."""
    from ams.store import record_edge

    seed = _add(store, "调度器改用 grpc", subject="调度器")
    neighbour = _add(store, "proto 定义需要评审", subject="proto")
    record_edge(store, src_fact=seed, dst_fact=neighbour, etype="depends_on")

    indexer = Indexer(store)
    indexer.repair()
    deep = Retriever(store, indexer=indexer, budget=RetrievalBudget(depth=1))
    flat = Retriever(store, indexer=indexer, budget=RetrievalBudget(depth=1))

    assert neighbour in [hit.fact_id for hit in deep.search("调度器", project_id="p1").hits]
    # Explicitly flat still means flat.
    assert neighbour not in [
        hit.fact_id for hit in flat.search("调度器", project_id="p1", depth=0).hits
    ]


def test_depth_is_clamped_and_reported(store: FactStore) -> None:
    _add(store, "插件计划周四上线", subject="插件")
    indexer = Indexer(store)
    indexer.repair()
    retriever = Retriever(store, indexer=indexer, budget=RetrievalBudget(depth=0, max_depth=2))
    result = retriever.search("插件上线", project_id="p1", limit=5, depth=9)
    assert result.depth_reached <= 2


def test_the_node_budget_truncates_rather_than_giving_up(store: FactStore) -> None:
    """§10 says truncation, not timeout: a timeout cannot say whether there was more."""
    for index in range(8):
        _add(store, f"插件计划上线第{index}步", subject=f"插件{index}")
    indexer = Indexer(store)
    indexer.repair()
    retriever = Retriever(store, indexer=indexer, budget=RetrievalBudget(depth=0, nodes=2))
    result = retriever.search("插件计划上线", project_id="p1", limit=8, depth=0)

    assert len(result.hits) <= 2
    assert "budget" in result.dropped_for


def test_config_limits_reach_the_retriever() -> None:
    """The whole point of ``from_config``: change the config, change the behaviour."""
    from ams.config import Config, LlmConfig

    config = Config(
        db_path=":memory:",
        llm=LlmConfig(side_llm_endpoint="http://side:1/v1", side_llm_model="side"),
        diffusion_max_depth=2,
        diffusion_max_nodes=7,
        diffusion_max_tokens=123,
    )
    budget = RetrievalBudget.from_config(config)
    assert budget.effective_depth == 2
    assert budget.nodes == 7
    assert budget.tokens == 123
