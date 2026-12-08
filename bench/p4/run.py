"""P4: does reflection buy enough latency to justify a scheduler?

§12's exit criterion for this phase is a decision, not a feature:

    **先做实时 vs 沉思对照，收益 < 30% 则不建调度器**；经验/流程证据覆盖 100%

So this harness answers two questions and stops:

1. **Coverage** — is every lesson and playbook view bound to evidence that still resolves?
   Reported per kind, because "100%" over a table with no lesson views is a tautology.
2. **Latency** — how much of the live path does a view actually replace?

Run: ``PYTHONPATH=src python bench/p4/run.py``

**What "the live path" is here, precisely.** A question of the form "what have we learned
about project X" is answered by running the induction over X's facts every time. A view
answers the same question from a stored recipe plus evidence ids. Both paths then need the
same evidence *text* and the same slot-filling, so reflection buys latency only on the
induction, never on tokens — the harness prints that split rather than a single number.

Two benefits are reported, because the honest headline depends on an assumption the
harness cannot test:

``induction_benefit``
    Lookup time against induction time. This is the upper bound: the best the view could
    possibly do, per query, on the part of the live path it replaces.
``end_to_end_benefit``
    The same replacement inside a full answer, which also pays for reading the evidence and
    for the side LLM writing prose from it. The synthesis cost is modelled, not measured —
    no LLM is called here — so the harness reports the decision under a conservative and a
    generous assumption and shows both.

The decision rule is applied to the conservative end-to-end number, because building a
scheduler is the expensive mistake and the generous number is the one that would talk me
into it.
"""

from __future__ import annotations

import importlib.util
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ams.edges import EdgeGenerator
from ams.reflect import consolidate, consolidate_and_save
from ams.storage.db import open_database
from ams.store import FactStore
from ams.views import ViewKind, evidence_coverage

REPORT = ROOT / "bench" / "p4" / "reports" / "synthetic-v0-p4.json"
P3 = ROOT / "bench" / "p3" / "run.py"

# How much of a real answer is the side LLM writing prose from the evidence. Modelled, not
# measured: the conservative end is deliberately at the top of what a small model needs for
# a paragraph, so the scheduler has to earn its keep against a hard number.
SYNTHESIS_MS = {"conservative": 2000.0, "generous": 500.0}
BENEFIT_GATE = 0.30
REPEATS = 7


def _p3():
    """The P3 harness, reused so both phases measure the same store."""
    spec = importlib.util.spec_from_file_location("p3_harness_for_p4", P3)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _median_ms(callable_, repeats: int = REPEATS) -> float:
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        callable_()
        samples.append((time.perf_counter() - started) * 1000.0)
    return statistics.median(samples)


def measure() -> dict:
    p3 = _p3()
    corpus = p3.load_corpus()
    index = p3.source_index()

    with tempfile.TemporaryDirectory() as tmp:
        database = open_database(Path(tmp) / "p4.sqlite3")
        try:
            store = FactStore(database)
            mapping, _ = p3.seed(store, corpus["labels"], index)
            EdgeGenerator(store).generate()
            projects = sorted({fact["project_id"] for fact in _rows(database)})

            # The live path, measured once per project: answering *any* question without
            # the view layer means running the whole induction, so that is the cost of one
            # question, not the cost of every question.
            live: dict[str, dict[tuple[str, str, str], tuple[str, ...]]] = {}
            induction_ms: dict[str, float] = {}
            for project_id in projects:
                live[project_id] = {
                    _slot_key(view.derivation): view.evidence_facts
                    for view in consolidate(store, project_id=project_id)
                }
                induction_ms[project_id] = _median_ms(
                    lambda project=project_id: consolidate(store, project_id=project)
                )

            # Store the induction once. From here on the comparison is: rerun it, or look
            # the result up.
            stored = consolidate_and_save(store)
            coverage = evidence_coverage(store)
            queries = [
                _query(store, view, live[view.project_id], induction_ms[view.project_id])
                for view in sorted(stored, key=lambda view: view.view_id)
            ]
            retrieval = measure_retrieval(store, stored)

            summary = _summary(queries, facts=len(mapping))
            return {
                "corpus": "synthetic-v0",
                "facts": len(mapping),
                "projects": projects,
                "views_stored": len(stored),
                "views_by_kind": _count_kinds(stored),
                "coverage": coverage,
                "induction_ms_per_project": {
                    project: round(value, 4) for project, value in induction_ms.items()
                },
                "queries": queries,
                "retrieval": retrieval,
                "summary": summary,
                "decision": _decision(summary),
                "gates": {**_gates(coverage, queries), **_retrieval_gates(retrieval)},
            }
        finally:
            database.close()


def measure_retrieval(store: FactStore, views: list) -> dict:
    """The retrieval path with the view channel on and off.

    Two numbers that are worth having and are not circular:

    ``degradation_rate``
        Of the queries a view claimed, how many still had to go live. Measured twice, fresh
        and after expiring every view, because a metric that cannot move is not a metric.
    ``channel_precision``
        Of the facts the view channel contributed, how many survived into the final answer.
        This is the one test of the channel that is not circular: the queries here are built
        from the views' own slots, so recall is guaranteed — what is not guaranteed is that
        the channel's facts beat the lexical and semantic paths into the top ``limit``.
    """
    from ams.index import Indexer
    from ams.retrieve import Retriever, degradation_rate

    indexer = Indexer(store)
    indexer.repair()
    retriever = Retriever(store, indexer)

    claimed = [
        retriever.search(
            _q(view),
            project_id=view.project_id,
        )
        for view in sorted(views, key=lambda view: view.view_id)
    ]
    # A tight limit on purpose: with ``limit=10`` and evidence sets of three to six facts,
    # precision would be near 1 by construction. At three, the channel has to outrank the
    # lexical and semantic paths to be seen at all.
    tight = [
        retriever.search(_q(view), project_id=view.project_id, limit=3)
        for view in sorted(views, key=lambda view: view.view_id)
    ]
    unrelated = [
        retriever.search(text, project_id=views[0].project_id if views else None)
        for text in ("数据库连接池超时配置", "打款回调重试策略")
    ]

    contributed = sum(len(result.view_facts) for result in tight)
    survived = sum(
        len(set(result.view_facts) & {hit.fact_id for hit in result.hits}) for result in tight
    )

    with_views = _median_ms(
        lambda: [retriever.search(_q(view), project_id=view.project_id) for view in views]
    )
    without_views = _median_ms(
        lambda: [
            retriever.search(_q(view), project_id=view.project_id, use_views=False)
            for view in views
        ]
    )

    expired = _expire_all(store, views)
    after_expiry = [
        retriever.search(_q(view), project_id=view.project_id) for view in views
    ]
    per_query_with = with_views / len(views) if views else 0.0
    per_query_without = without_views / len(views) if views else 0.0

    return {
        "queries": len(claimed),
        "views_due": sum(result.views_due for result in claimed),
        "view_hits": sum(1 for result in claimed if result.view_hit),
        "degradation_rate_fresh": round(degradation_rate(claimed), 4),
        "degradation_rate_expired": round(degradation_rate(after_expiry), 4),
        "degradation_rate_unrelated": round(degradation_rate(unrelated), 4),
        "channel_facts_contributed": contributed,
        "channel_facts_in_answer": survived,
        "channel_precision_at_3": round(survived / contributed, 4) if contributed else 0.0,
        "search_ms_per_query_with_views": round(per_query_with, 4),
        "search_ms_per_query_without_views": round(per_query_without, 4),
        "channel_overhead_ratio": (
            round(per_query_with / per_query_without, 4) if per_query_without else None
        ),
        "expired_views": expired,
    }


def _q(view) -> str:
    return f"{view.derivation.get('subject', '')} {view.derivation.get('predicate', '')}".strip()


def _expire_all(store: FactStore, views: list) -> int:
    with store.db.transaction() as connection:
        cursor = connection.execute(
            "UPDATE views SET coverage_end = '2026-01-01' WHERE coverage_end >= '2026-01-02'"
        )
        return cursor.rowcount or 0


def _retrieval_gates(retrieval: dict) -> dict[str, dict[str, object]]:
    return {
        "degradation_rate_is_observable": {
            "value": [retrieval["degradation_rate_fresh"], retrieval["degradation_rate_expired"]],
            "pass": retrieval["views_due"] > 0
            and retrieval["degradation_rate_fresh"] == 0.0
            and retrieval["degradation_rate_expired"] == 1.0,
        },
        "view_channel_reaches_the_answer": {
            "value": retrieval["channel_precision_at_3"],
            "pass": retrieval["channel_precision_at_3"] > 0.0,
        },
        "unrelated_queries_are_not_degraded": {
            "value": retrieval["degradation_rate_unrelated"],
            "pass": retrieval["degradation_rate_unrelated"] == 0.0,
        },
    }


def _slot_key(derivation) -> tuple[str, str, str]:
    return (
        str(derivation.get("project_id", "")),
        str(derivation.get("subject", "")),
        str(derivation.get("predicate", "")),
    )


def _rows(database) -> list:
    return database.connection.execute(
        "SELECT DISTINCT project_id FROM facts ORDER BY project_id"
    ).fetchall()


def _count_kinds(views) -> dict[str, int]:
    counts: dict[str, int] = {}
    for view in views:
        counts[str(view.kind)] = counts.get(str(view.kind), 0) + 1
    return counts


def _query(
    store: FactStore,
    view,
    live_answers: dict[tuple[str, str, str], tuple[str, ...]],
    induction_ms: float,
) -> dict[str, object]:
    """One view, compared against the live path before the clock is started."""
    stored_answer = tuple(view.evidence_facts)
    live_answer = live_answers.get(_slot_key(view.derivation), ())
    lookup_ms = _median_ms(lambda: _lookup(store, view))

    return {
        "view_id": view.view_id,
        "project_id": view.project_id,
        "kind": str(view.kind),
        "subject": view.derivation.get("subject", ""),
        "evidence": len(stored_answer),
        "answers_agree": set(live_answer) == set(stored_answer),
        "live_ms": round(induction_ms, 4),
        "lookup_ms": round(lookup_ms, 4),
        "induction_benefit": round(_benefit(induction_ms, lookup_ms, 0.0), 4),
        "end_to_end_benefit": {
            name: round(_benefit(induction_ms, lookup_ms, synthesis), 4)
            for name, synthesis in SYNTHESIS_MS.items()
        },
    }


def _lookup(store: FactStore, view) -> bool:
    """Serving a view: the deadline check plus one query for evidence liveness.

    Deliberately not ``check()``: the replay that proves a view reproducible is governance
    work, and running it on the hot path would make reflection cost exactly what it
    replaces, turning the comparison into a tautology. What the hot path may skip is bounded
    by the deadline, which is what ``coverage_end`` is for.
    """
    from ams.views import live_subset

    usable = view.status.value not in ("invalid", "superseded") and bool(view.coverage_end)
    return usable and len(live_subset(store, view.evidence_facts)) == len(view.evidence_facts)


def _benefit(live_ms: float, lookup_ms: float, synthesis_ms: float) -> float:
    """Share of the answer's latency the view removes."""
    live_total = live_ms + synthesis_ms
    view_total = lookup_ms + synthesis_ms
    if live_total <= 0:
        return 0.0
    return 1.0 - (view_total / live_total)


def _summary(queries: list[dict], *, facts: int = 0) -> dict[str, object]:
    if not queries:
        return {
            "queries": 0,
            "facts": facts,
            "mean_induction_benefit": 0.0,
            "mean_end_to_end_benefit": {name: 0.0 for name in SYNTHESIS_MS},
            "all_answers_agree": True,
            "ms_per_fact": None,
            "break_even_facts": None,
        }
    mean_live = statistics.mean(q["live_ms"] for q in queries)
    mean_lookup = statistics.mean(q["lookup_ms"] for q in queries)
    per_fact = (mean_live / facts) if facts else None
    return {
        "queries": len(queries),
        "facts": facts,
        "mean_live_ms": round(mean_live, 4),
        "mean_lookup_ms": round(mean_lookup, 4),
        "ms_per_fact": None if per_fact is None else round(per_fact, 6),
        "mean_induction_benefit": round(
            statistics.mean(q["induction_benefit"] for q in queries), 4
        ),
        "mean_end_to_end_benefit": {
            name: round(statistics.mean(q["end_to_end_benefit"][name] for q in queries), 4)
            for name in SYNTHESIS_MS
        },
        "all_answers_agree": all(q["answers_agree"] for q in queries),
        "break_even_facts": _break_even(per_fact, SYNTHESIS_MS["conservative"]),
    }


def _break_even(ms_per_fact: float | None, synthesis_ms: float) -> int | None:
    """Facts per project at which a view starts removing ``BENEFIT_GATE`` of the latency.

    With a lookup close to zero, ``benefit = n·p / (n·p + s)``, so solving for the gate
    gives ``n = g·s / ((1-g)·p)``. Reported because the measured corpus sits far below it:
    a decision sampled at 624 facts says nothing about a store of millions.
    """
    if not ms_per_fact:
        return None
    numerator = BENEFIT_GATE * synthesis_ms
    denominator = (1.0 - BENEFIT_GATE) * ms_per_fact
    return int(round(numerator / denominator))


def _decision(summary: dict) -> dict[str, object]:
    """§12's rule, applied to the conservative number.

    The decision is scale-dependent in a way the synthetic corpus cannot show, so the
    break-even is computed too: reflection is worth a scheduler once the live induction is
    long enough that removing it changes the *total* answer latency by 30%. Below that
    point the prose synthesis dominates and the scheduler would be pure upkeep.
    """
    benefit = summary["mean_end_to_end_benefit"]["conservative"]
    generous = summary["mean_end_to_end_benefit"]["generous"]
    return {
        "rule": f"skip the scheduler unless benefit >= {BENEFIT_GATE:.0%}",
        "decided_on": "conservative",
        "benefit_used": benefit,
        "scheduler": "build" if benefit >= BENEFIT_GATE else "skip",
        "sensitive_to_assumption": (benefit < BENEFIT_GATE) != (generous < BENEFIT_GATE),
        "break_even_facts": summary.get("break_even_facts"),
        "measured_scale_facts": summary.get("facts"),
    }


def _gates(coverage: dict, queries: list[dict]) -> dict[str, dict[str, object]]:
    per_kind = coverage["by_kind"]
    lesson_playbook = {
        kind: per_kind.get(kind, {"views": 0, "live_evidence": 0})
        for kind in ("lesson", "playbook")
    }
    covered = all(
        bucket["views"] == bucket["live_evidence"] for bucket in lesson_playbook.values()
    )
    return {
        "lesson_playbook_evidence_coverage": {
            "value": coverage["coverage"],
            "by_kind": lesson_playbook,
            "pass": covered and coverage["uncovered"] == [],
        },
        "views_are_reproducible_by_the_live_path": {
            "value": all(query["answers_agree"] for query in queries),
            "pass": bool(queries) and all(query["answers_agree"] for query in queries),
        },
        "latency_benefit_measured": {
            "value": len(queries),
            "pass": len(queries) > 0,
        },
    }


def main() -> int:
    summary = measure()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"facts               : {summary['facts']}")
    print(f"projects            : {len(summary['projects'])}")
    print(f"views stored        : {summary['views_stored']}  {summary['views_by_kind']}")
    print()
    print(f"coverage            : {summary['coverage']['coverage']:.4f}  {summary['coverage']['by_kind']}")
    print()
    counted = summary["summary"]
    print(f"queries             : {counted['queries']}")
    print(f"live induction      : {counted.get('mean_live_ms')} ms")
    print(f"view lookup         : {counted.get('mean_lookup_ms')} ms")
    print(f"induction benefit   : {counted['mean_induction_benefit']:.4f}")
    for name, value in counted["mean_end_to_end_benefit"].items():
        print(f"end-to-end benefit  : {value:.4f}  ({name} synthesis assumption)")
    print()
    decision = summary["decision"]
    print(f"decision            : {decision['scheduler']} the scheduler")
    print(f"  rule              : {decision['rule']}")
    print(f"  on                : {decision['benefit_used']:.4f} ({decision['decided_on']})")
    print(f"  break-even        : {decision['break_even_facts']} facts/project"
          f"  (measured at {decision['measured_scale_facts']})")
    if decision["sensitive_to_assumption"]:
        print("  note              : the decision flips with the synthesis assumption")
    print()
    for name, gate in summary["gates"].items():
        mark = "PASS" if gate["pass"] else "FAIL"
        print(f"  {mark}  {name}")
    return 0 if all(gate["pass"] for gate in summary["gates"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
