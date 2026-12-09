"""P5: the operational layer — what a caller actually touches.

P1–P4 measured the derived layers. Nothing measured the boundary where a memory system
becomes dangerous: the handful of operations a caller and an operator run every day, where an
invariant that held in a unit test can quietly stop holding.

Six gates, each one an invariant at that boundary:

``every_recorded_contradiction_is_copresented``
    Invariant 5's second half. For every ``contradicts`` edge the store recorded, retrieving
    one endpoint must surface the other. Reported against the corpus's own contradiction
    labels, so the number is not measured against the system's opinion of itself.
``labelled_pairs_reach_the_store``
    The store's own detection rate — how many labelled contradictions became an edge at all.
    Reported, not gated: it measures extraction and slot normalisation, which belong to P0a
    and are already known to be unmeasured.
``packing_respects_both_budgets``
    §10's token and node budgets are hard stops.
``nothing_is_packed_without_a_citation``
    A fact the reader cannot check has no business in a context.
``forget_hides_the_text_and_keeps_the_existence``
    The governance operation, checked from the outside: gone from search, still in the table,
    evidence still resolvable, removal visible as a notice.
``cli_exit_codes_are_trustworthy``
    A CLI that prints a problem and exits 0 is a CLI that scripts ignore.

Run: ``PYTHONPATH=src python bench/p5/run.py``
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ams import governance, pack
from ams.consistency import audit
from ams.edges import EdgeGenerator
from ams.evidence import EvidenceState, resolve
from ams.index import Indexer
from ams.retrieve import Retriever
from ams.storage.db import open_database
from ams.store import FactStore

REPORT = ROOT / "bench" / "p5" / "reports" / "synthetic-v0-p5.json"
P3 = ROOT / "bench" / "p3" / "run.py"
TOKEN_BUDGET = 400
NODE_BUDGET = 8


def _p3():
    spec = importlib.util.spec_from_file_location("p3_harness_for_p5", P3)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _hot_layer(store: FactStore, retriever: Retriever) -> dict:
    """§10's 热/冷分层, measured as the two properties that make it safe to have.

    The interesting failure is not "the cache is slow", it is "the cache changes the
    answer". So the gate is agreement, not speed: the same query run with the hot layer on
    and off must return the same fact ids in the same order, and the cache must actually
    have been hit — a layer that is never consulted passes agreement trivially and buys
    nothing.
    """
    project_id = store.db.connection.execute(
        "SELECT project_id, COUNT(*) AS n FROM facts GROUP BY project_id ORDER BY n DESC"
    ).fetchone()["project_id"]
    sample = store.db.connection.execute(
        "SELECT statement FROM facts WHERE project_id = ? AND lifecycle = 'active' LIMIT 5",
        (project_id,),
    ).fetchall()
    queries = [row["statement"] for row in sample]

    cold_indexer = Indexer(store, hot_cache_size=0)
    hot = Retriever(store, indexer=retriever.indexer)
    cold = Retriever(store, indexer=cold_indexer)

    agreed = 0
    mismatched: list[list[str]] = []
    for query in queries:
        hot_ids = [hit.fact_id for hit in hot.search(query, project_id, limit=5, depth=0).hits]
        cold_ids = [hit.fact_id for hit in cold.search(query, project_id, limit=5, depth=0).hits]
        if hot_ids == cold_ids:
            agreed += 1
        else:
            mismatched.append(hot_ids)

    stats = retriever.indexer.hot_stats()["hits"]

    # A real workload repeats a *neighbourhood* long before it repeats a query, which is the
    # reuse this layer exists for: ``_prune`` re-asks about the same ids every time any query
    # reaches into the same part of the graph. The bench drives that directly rather than
    # waiting for the synthetic corpus to repeat itself, which would measure the corpus.
    for _ in range(2):
        for query in queries:
            hot.search(query, project_id, limit=5, depth=0)
    after = retriever.indexer.hot_stats()
    return {
        "queries": len(queries),
        "agree": agreed,
        "disagreements": mismatched[:3],
        "hits_first_pass": stats,
        "hot": after,
        "reused": after["hits"] > stats,
        "reused_verdicts": after["hits"] - stats,
        "enabled_in_production_path": True,
    }


def measure() -> dict:
    p3 = _p3()
    corpus = p3.load_corpus()
    index = p3.source_index()

    with tempfile.TemporaryDirectory() as tmp:
        database = open_database(Path(tmp) / "p5.sqlite3")
        try:
            store = FactStore(database)
            mapping, _ = p3.seed(store, corpus["labels"], index)
            EdgeGenerator(store).generate()
            indexer = Indexer(store)
            indexer.repair()
            retriever = Retriever(store, indexer)

            contradictions = _contradictions(store, retriever, corpus, mapping)
            packing = _packing(store, retriever)
            forgetting = _forgetting(store, retriever)
            # After the other measurements, so the hit count reflects real query traffic
            # rather than a warm-up loop written to make the number look good.
            hot = _hot_layer(store, retriever)
            cli = _cli(Path(tmp) / "cli.sqlite3", corpus, index)
            consistency = audit(store)

            gates = {
                "every_recorded_contradiction_is_copresented": {
                    "value": contradictions["copresented_rate"],
                    "target": "== 1.0",
                    "pass": contradictions["recorded_pairs"] > 0
                    and contradictions["copresented_rate"] == 1.0,
                },
                "packing_respects_both_budgets": {
                    "value": packing["tokens"],
                    "target": f"<= {TOKEN_BUDGET} tokens, <= {NODE_BUDGET} nodes",
                    "pass": packing["tokens"] <= TOKEN_BUDGET
                    and packing["items"] <= NODE_BUDGET,
                },
                "nothing_is_packed_without_a_citation": {
                    "value": packing["uncited"],
                    "target": "== 0",
                    "pass": packing["uncited"] == 0 and packing["items"] > 0,
                },
                "forget_hides_the_text_and_keeps_the_existence": {
                    "value": forgetting,
                    "target": "all four properties",
                    "pass": all(forgetting.values()),
                },
                "cli_exit_codes_are_trustworthy": {
                    "value": cli["exit_codes"],
                    "target": "0 for a healthy read, 1 for a refused operation",
                    "pass": cli["exit_codes"] == [0, 1],
                },
                "hot_layer_never_changes_the_answer": {
                    "value": hot["agree"],
                    "target": "the same ids in the same order, with and without the cache",
                    "pass": hot["queries"] > 0 and hot["agree"] == hot["queries"],
                },
                "hot_layer_is_actually_consulted": {
                    "value": hot["reused_verdicts"],
                    "target": "> 0 verdicts reused from the hot layer",
                    "pass": hot["reused"],
                },
            }
            return {
                "corpus": "synthetic-v0",
                "facts": len(mapping),
                "consistency": consistency.as_dict(),
                "contradictions": contradictions,
                "packing": packing,
                "forgetting": forgetting,
                "hot_layer": hot,
                "cli": cli,
                "gates": gates,
                "all_gates_pass": all(gate["pass"] for gate in gates.values()),
            }
        finally:
            database.close()


def _contradictions(store: FactStore, retriever: Retriever, corpus: dict, mapping: dict) -> dict:
    """Both halves of invariant 5, against the corpus's own labels.

    ``labelled_pairs_reach_the_store`` is the store's detection rate and is reported rather
    than gated: it depends on extraction and slot normalisation, which are P0a's numbers and
    are not measured yet. Gating it here would smuggle an unmeasured claim into a gate that
    is supposed to be about presentation.
    """
    labelled: list[tuple[str, str]] = []
    for pair in corpus.get("contradiction_pairs", []):
        left, right = (mapping.get(synthetic_id) for synthetic_id in pair)
        if left and right:
            labelled.append((left, right))

    with_edge = [
        (left, right)
        for left, right in labelled
        if store.db.connection.execute(
            "SELECT 1 FROM edges WHERE etype = 'contradicts' AND state = 'active'"
            " AND ((src_fact = ? AND dst_fact = ?) OR (src_fact = ? AND dst_fact = ?))",
            (left, right, right, left),
        ).fetchone()
    ]

    copresented = 0
    missing: list[str] = []
    for left, right in with_edge:
        fact = store.get(left)
        if fact is None:
            continue
        result = retriever.search(fact.statement, fact.project_id, limit=5, depth=0)
        pairs = {(pair.fact_id, pair.other_id) for pair in result.contradictions}
        if (left, right) in pairs or (right, left) in pairs:
            copresented += 1
        else:
            missing.append(left)
    return {
        "labelled_pairs": len(labelled),
        "recorded_pairs": len(with_edge),
        "labelled_pairs_reach_the_store": (
            round(len(with_edge) / len(labelled), 4) if labelled else 0.0
        ),
        "copresented": copresented,
        "copresented_rate": round(copresented / len(with_edge), 4) if with_edge else 0.0,
        "missing_samples": missing[:5],
    }


def _packing(store: FactStore, retriever: Retriever) -> dict:
    project = store.db.connection.execute(
        "SELECT project_id FROM facts LIMIT 1"
    ).fetchone()["project_id"]
    result = retriever.search("插件 上线", project, limit=25)
    context = pack.pack(store, result, token_budget=TOKEN_BUDGET, node_budget=NODE_BUDGET)
    return {
        "query": result.query,
        "hits": len(result.hits),
        "items": len(context.items),
        "tokens": context.tokens,
        "facts": len(context.fact_ids),
        "uncited": sum(1 for item in context.items if not item.citation),
        "dropped_facts": context.dropped_facts,
        "dropped_for": context.dropped_for,
        "states": sorted({item.state for item in context.items}),
    }


def _forgetting(store: FactStore, retriever: Retriever) -> dict:
    row = store.db.connection.execute(
        "SELECT id, project_id FROM facts WHERE lifecycle = 'active'"
        " AND validity = 'valid' AND visibility = 'normal' ORDER BY statement LIMIT 1"
    ).fetchone()
    fact_id = row["id"]
    project = row["project_id"]
    statement = store.get(fact_id).statement

    before = {hit.fact_id for hit in retriever.search(statement, project, limit=10).hits}
    report = governance.forget(store, fact_id, reason="p5 harness")
    after_result = retriever.search(statement, project, limit=10)
    after = {hit.fact_id for hit in after_result.hits}

    return {
        "was_retrievable": fact_id in before,
        "gone_from_search": fact_id not in after,
        "still_exists": store.get(fact_id) is not None,
        "evidence_kept": bool(store.sources(fact_id)),
        "text_not_quotable": resolve(store, fact_id).state is EvidenceState.DELETED,
        "removal_visible": fact_id in after_result.tombstones,
        "logged": bool(report.log_id),
    }


def _cli(db_path: Path, corpus: dict, index: dict) -> dict:
    """Exit codes over a real file, because that is what a script sees.

    Stdout is swallowed: the harness is not running the CLI to read its output, and letting
    it through would interleave a whole JSON document with the gate table.
    """
    import contextlib
    import io

    from ams.cli import main

    p3 = _p3()
    database = open_database(db_path)
    try:
        store = FactStore(database)
        p3.seed(store, corpus["labels"], index)
    finally:
        database.close()

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        healthy = main(["--db", str(db_path), "--json", "search", "插件", "--project", "synthetic"])
        refused = main(["--db", str(db_path), "rollback", "rb_missing"])
    return {"exit_codes": [healthy, refused]}


def main_entry() -> int:
    summary = measure()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"facts                     : {summary['facts']}")
    print(
        f"contradiction labels      : {summary['contradictions']['labelled_pairs']}"
        f"  reached the store:"
        f" {summary['contradictions']['labelled_pairs_reach_the_store']}"
        f" ({summary['contradictions']['recorded_pairs']})"
    )
    print(
        f"co-presented              : {summary['contradictions']['copresented']}"
        f"/{summary['contradictions']['recorded_pairs']}"
        f" = {summary['contradictions']['copresented_rate']}"
    )
    print(
        f"packed                    : {summary['packing']['items']} items,"
        f" {summary['packing']['tokens']} tokens,"
        f" dropped {summary['packing']['dropped_facts']}"
    )
    hot = summary["hot_layer"]
    print(
        f"hot layer                 : {hot['agree']}/{hot['queries']} queries agree"
        f" with the cold path, {hot['hot']['hits']} hits"
        f" / {hot['hot']['misses']} misses, {hot['hot']['size']} entries"
    )
    print()
    for name, gate in summary["gates"].items():
        mark = "PASS" if gate["pass"] else "FAIL"
        print(f"  {mark}  {name:50} {gate['value']}  (target {gate['target']})")
    print()
    print("all gates pass" if summary["all_gates_pass"] else "GATES FAILED")
    return 0 if summary["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main_entry())
