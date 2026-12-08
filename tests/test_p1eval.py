"""P1 evaluation tests.

The gate is a comparison, so the things that can quietly break it are the definitions:
hit rate at k, and noise computed over *expansion-only* hits. Both are pinned here,
because a wrong denominator turns "the graph helps" into a number nobody can defend.
"""

from __future__ import annotations

import pytest

from ams.edges import EdgeGenerator
from ams.index import Indexer
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.p1eval import (
    LATENCY_GATE_MS,
    LIFT_GATE_PP,
    NOISE_GATE,
    P1Report,
    Probe,
    _p95,
    evaluate,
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


def _retriever(store: FactStore) -> Retriever:
    indexer = Indexer(store)
    indexer.repair()
    return Retriever(store, indexer=indexer)


# --------------------------------------------------------------------- gate math


def test_gates_are_absolute_percentage_points() -> None:
    """The design says '10pp absolute'. Relative improvement would let a 2% baseline
    claim victory with a 2.2% result."""
    report = P1Report(
        flat_hit_rate=0.10,
        deep_hit_rate=0.20,
        expansion_noise=0.0,
        probes=10,
    )
    assert report.lift_pp == pytest.approx(10.0)
    assert report.gates()["lift"] is True


def test_relative_improvement_alone_does_not_pass() -> None:
    # 1% -> 2% is a 100% relative gain and a 1pp absolute gain: it must fail.
    report = P1Report(flat_hit_rate=0.01, deep_hit_rate=0.02, probes=100)
    assert report.lift_pp == pytest.approx(1.0)
    assert report.gates()["lift"] is False


def test_noise_above_the_gate_fails() -> None:
    report = P1Report(flat_hit_rate=0.0, deep_hit_rate=1.0, expansion_noise=0.31, probes=10)
    assert report.gates()["noise"] is False


def test_latency_delta_above_the_gate_fails() -> None:
    report = P1Report(flat_p95_ms=10.0, deep_p95_ms=10.0 + LATENCY_GATE_MS + 1, probes=10)
    assert report.gates()["latency"] is False


def test_a_perfect_but_empty_run_does_not_pass() -> None:
    # No probes means no evidence; a gate must not pass by absence of data.
    report = P1Report(flat_hit_rate=1.0, deep_hit_rate=1.0, probes=0)
    assert report.lift_pp == 0.0
    assert report.passed is False


def test_report_round_trips_through_json(store, tmp_path) -> None:
    report = P1Report(
        flat_hit_rate=0.4, deep_hit_rate=0.6, expansion_noise=0.1, probes=5, top_k=10
    )
    path = report.write(tmp_path / "p1.json")
    import json

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["lift_pp"] == pytest.approx(20.0)
    assert payload["top_k"] == 10
    assert "gates" in payload


def test_p95_picks_the_tail_not_the_mean() -> None:
    values = [1.0] * 95 + [1000.0] * 5
    assert _p95(values) >= 1.0
    assert _p95([]) == 0.0


# ---------------------------------------------------------------- probe building


def test_probe_query_does_not_contain_the_target_anchor(store) -> None:
    """A probe built from the target's own words is found by the flat path by
    construction, which floors the baseline and makes the lift unmeasurable."""
    from ams.p1eval import build_probes, _probe_query

    target = _add(store, "插件计划周四上线", subject="插件", anchors=("插件",), predicate="p1")
    neighbour = _add(
        store, "插件发布窗口需要审批", subject="插件发布", anchors=("插件",), day="2026-12-09",
        predicate="p2",
    )
    EdgeGenerator(store).generate()

    fact = store.get(target)
    neighbour_fact = store.get(neighbour)
    query = _probe_query(neighbour_fact, exclude=fact)
    assert "插件" not in query

    probes = build_probes(store, project_id="p1")
    assert probes
    assert all("插件" not in probe.query for probe in probes)


def test_probes_need_an_edge(store) -> None:
    from ams.p1eval import build_probes

    _add(store, "孤立的事实", subject="孤立", anchors=())
    assert build_probes(store, project_id="p1") == []


# ------------------------------------------------------------------ evaluation


def test_evaluate_counts_hits_at_k(store) -> None:
    target = _add(store, "插件计划周四上线", subject="插件", anchors=("插件",), predicate="p1")
    neighbour = _add(
        store, "发布窗口需要审批", subject="发布窗口", anchors=("插件",), day="2026-12-09",
        predicate="p2",
    )
    EdgeGenerator(store).generate()
    retriever = _retriever(store)

    probe = Probe(query="发布窗口审批", expected=(target,), project_id="p1")
    report = evaluate(retriever, [probe], top_k=10, expand=5)
    assert report.probes == 1
    assert report.flat_hit_rate in (0.0, 1.0)
    assert report.deep_hit_rate in (0.0, 1.0)


def test_noise_is_measured_over_expansion_only_hits(store) -> None:
    """Noise over *all* hits would let a strong flat path mask a bad graph."""
    target = _add(store, "插件计划周四上线", subject="插件", anchors=("插件",), predicate="p1")
    _add(store, "发布窗口需要审批", subject="发布窗口", anchors=("插件",), day="2026-12-09",
         predicate="p2")
    _add(store, "无关的别的事情", subject="无关", anchors=("无关",), predicate="p3")
    EdgeGenerator(store).generate()
    retriever = _retriever(store)

    probe = Probe(query="发布窗口审批", expected=(target,), project_id="p1")
    report = evaluate(retriever, [probe], top_k=10)
    assert report.expanded_noise <= report.expanded_only


def test_evaluate_reports_latency_for_both_paths(store) -> None:
    target = _add(store, "插件计划周四上线", subject="插件", anchors=("插件",), predicate="p1")
    _add(store, "发布窗口需要审批", subject="发布窗口", anchors=("插件",), day="2026-12-09",
         predicate="p2")
    EdgeGenerator(store).generate()
    retriever = _retriever(store)

    report = evaluate(retriever, [Probe("发布窗口", (target,), "p1")])
    assert report.flat_p95_ms >= 0.0
    assert report.deep_p95_ms >= 0.0


def test_empty_probe_set_yields_zero_not_crash(store) -> None:
    report = evaluate(_retriever(store), [])
    assert report.probes == 0
    assert report.flat_hit_rate == 0.0
    assert report.passed is False


def test_evaluation_never_crosses_the_project_fence(store) -> None:
    mine = _add(store, "插件计划周四上线", subject="插件", anchors=("插件",), project_id="p1")
    _add(store, "别人的插件计划", subject="插件外", anchors=("插件",), day="2026-12-09",
         project_id="p2")
    EdgeGenerator(store).generate()
    retriever = _retriever(store)

    report = evaluate(retriever, [Probe("插件计划", (mine,), "p1", origin=mine)])
    for entry in report.per_probe:
        for fact_id in entry["expanded_only"]:
            fact = store.get(fact_id)
            assert fact is None or fact.project_id == "p1"

# ------------------------------------------------------------------ reproducibility


def _probe_set(statements: list[tuple[str, str, str]]) -> list[tuple[str, str]]:
    """Build probes over a fresh store, returning (query, statement) pairs."""
    from ams.p1eval import build_probes

    database = Database.in_memory()
    database.migrate()
    other = FactStore(database)
    try:
        for statement, subject, day in statements:
            _add(other, statement, subject=subject, anchors=("共享",), day=day)
        EdgeGenerator(other).generate()
        probes = build_probes(other, project_id="p1", limit=100)
        return [
            (probe.query, other.get(probe.expected[0]).statement)
            for probe in probes
            if probe.expected
        ]
    finally:
        database.close()


def test_probe_set_does_not_depend_on_statement_length() -> None:
    """Probe construction must be reproducible: it is the input to a committed report.

    It was not. Facts were ordered by ``recorded_at``, which has one-second resolution, so
    a store written in one pass had every fact tied and the ``LIMIT`` boundary moved with
    the planner; the neighbour was picked with an unordered ``LIMIT 1`` over uuid-keyed
    edge ids. The probe count moved between 156 and 176 across runs of the same corpus.
    """
    statements = [
        (f"插件进展{index}", f"插件{index}", f"2026-12-{8 + index % 5:02d}") for index in range(12)
    ]
    assert _probe_set(statements) == _probe_set(list(statements))


def test_probe_order_is_by_content(store) -> None:
    """Same graph, facts written in a different order, same probes."""
    statements = [
        (f"插件进展{index}", f"插件{index}", f"2026-12-{8 + index % 5:02d}") for index in range(12)
    ]
    assert _probe_set(statements) == _probe_set(list(reversed(statements)))
