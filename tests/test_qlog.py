"""Query log tests (§11): what the online metrics are computed from.

The failure these tests exist to catch is a log that silently records nothing. Every metric
in §13 degrades to "green" when the denominator is empty, so a broken write path looks like a
healthy system rather than a broken one.
"""

from __future__ import annotations

import json

import pytest

from ams import qlog
from ams.models.fact import FactSource, FactType
from ams.retrieve import Retriever
from ams.storage.db import Database
from ams.store import FactStore, build_fact


@pytest.fixture()
def store() -> FactStore:
    database = Database.in_memory()
    database.migrate()
    return FactStore(database)


def _add(store: FactStore, statement: str, *, subject: str = "s") -> str:
    fact = build_fact(
        statement=statement,
        sources=(FactSource(file_path="s.md", block_id="b1", block_hash="h", char_start=0,
                            char_end=len(statement)),),
        project_id="p1",
        fact_type=FactType.PLAN,
        subject=subject,
        predicate="p",
        object_=statement,
        valid_from="2026-12-08",
    )
    return store.add(fact).fact.fact_id


def _search(store: FactStore, query: str = "插件上线") -> "RetrievalResult":
    return Retriever(store).search(query, project_id="p1", limit=5, depth=0)


def test_a_query_produces_exactly_one_row(store: FactStore) -> None:
    _add(store, "插件计划周四上线", subject="插件")
    row_id = qlog.record(store, _search(store))
    assert row_id is not None
    assert qlog.metrics(store)["queries"] == 1


def test_the_row_carries_the_counts_the_metrics_need(store: FactStore) -> None:
    _add(store, "插件计划周四上线", subject="插件")
    result = _search(store)
    qlog.record(store, result, depth=0)

    record = qlog.recent(store, limit=1)[0]
    assert record.query == "插件上线"
    assert record.project_id == "p1"
    assert record.recall_total == sum(result.path_sizes.values())
    assert record.pruned == len(result.hits)
    assert record.dropped_facts == sum(item.count for item in result.dropped)
    assert json.loads(json.dumps(record.as_dict()))["project_id"] == "p1"


def test_an_empty_log_reports_none_not_zero(store: FactStore) -> None:
    """``0.0`` for "nothing was measured" is how a metric stays permanently green."""
    metrics = qlog.metrics(store)
    assert metrics["queries"] == 0
    assert metrics["view_hit_rate"] is None
    assert metrics["citation_rate"] is None
    assert metrics["degraded_query_rate"] is None
    assert metrics["mean_elapsed_ms"] is None


def test_metrics_read_the_newest_n(store: FactStore) -> None:
    for text in ("插件计划周四上线", "调度器改用 grpc", "proto 评审"):
        _add(store, text, subject=text[:2])
        qlog.record(store, _search(store, text[:2]))

    assert qlog.metrics(store)["queries"] == 3
    assert qlog.metrics(store, limit=2)["queries"] == 2


def test_recording_never_fails_the_query(store: FactStore, monkeypatch) -> None:
    """A log write is important enough to attempt and not important enough to raise."""
    _add(store, "插件计划周四上线", subject="插件")

    def boom(*args, **kwargs):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(store.db, "transaction", boom)
    assert qlog.record(store, _search(store)) is None


def test_truncate_keeps_the_newest(store: FactStore) -> None:
    _add(store, "插件计划周四上线", subject="插件")
    for query in ("一", "二", "三", "四"):
        qlog.record(store, _search(store, query))

    removed = qlog.truncate(store, keep=2)
    assert removed == 2
    assert [row.query for row in qlog.recent(store, limit=10)] == ["四", "三"]


def test_replay_inputs_are_the_queries(store: FactStore) -> None:
    _add(store, "插件计划周四上线", subject="插件")
    qlog.record(store, _search(store, "插件上线"))
    assert qlog.replay_inputs(store, limit=5) == ["插件上线"]
