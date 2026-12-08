"""P1 (D): sweep the edge sparsity knobs and show the trade-off.

The audit says the graph is too dense (mean degree 7.18 on 564 facts). The knobs that
control density are ``hub_cap``, the time window, and the minimum shared-anchor overlap.
This sweeps them and reports, for each combination, how dense the graph gets and whether
correctness survives.

Correctness is the constraint, not the objective: a sparse graph that links
contradicting pairs is not an improvement, it is a smaller mistake.

Run: ``PYTHONPATH=src python bench/p1/sweep.py``
"""

from __future__ import annotations

import json
import sys
import tempfile
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bench" / "p1"))

from ams.edgeaudit import audit_edges
from ams.edges import EdgeGenerator
from ams.store import FactStore
from ams.storage.db import open_database

from run import CORPUS, REPORT, load_labels, seed

TARGET = REPORT / "synthetic-v0-sweep.json"

HUB_CAPS = (3, 6, 12, 24)
WINDOWS = (1, 3, 7)
OVERLAPS = (1, 2)
PAIRWISE_CAPS = (1, 2, 3, 6)


def main() -> int:
    payload = json.loads(CORPUS.read_text(encoding="utf-8"))
    labels = load_labels()

    rows: list[dict[str, object]] = []
    for hub_cap, window, overlap, pairwise in product(
        HUB_CAPS, WINDOWS, OVERLAPS, PAIRWISE_CAPS
    ):
        with tempfile.TemporaryDirectory() as tmp:
            db = open_database(Path(tmp) / "sweep.sqlite3")
            try:
                store = FactStore(db)
                mapping = seed(store, labels)
                generator = EdgeGenerator(
                    store,
                    entity_window_days=window,
                    min_overlap=overlap,
                    hub_cap=hub_cap,
                    pairwise_cap=pairwise,
                )
                generated = generator.generate()

                pairs = [
                    (mapping[a], mapping[b])
                    for a, b in payload.get("contradiction_pairs", [])
                    if a in mapping and b in mapping
                ]
                audit = audit_edges(store, forbidden_pairs=pairs)
                facts = audit.facts or 1
                rows.append(
                    {
                        "hub_cap": hub_cap,
                        "window_days": window,
                        "min_overlap": overlap,
                        "pairwise_cap": pairwise,
                        "edges": audit.edges,
                        "same_entity": audit.per_type.get("same_entity", 0),
                        "before": audit.per_type.get("before", 0),
                        "mean_degree": round(audit.mean_degree, 3),
                        "degree_p95": audit.degree_p95,
                        "max_degree": audit.max_degree,
                        "precision": round(audit.precision, 4),
                        "wrong_pair": audit.wrong_pair,
                        # Edges per fact: the quantity that decides whether a 1-hop
                        # neighbourhood is a neighbourhood or the whole corpus.
                        "edges_per_fact": round(audit.edges / facts, 3),
                        "sparse_enough": audit.mean_degree <= 3.0,
                        "correct": audit.precision >= 0.95 and audit.wrong_direction == 0,
                    }
                )
            finally:
                db.close()

    summary = {
        "corpus": "synthetic-v0",
        "counts_toward_gate": False,
        "note": (
            "Density/quality trade-off for the edge generator. Thresholds are fitted on a "
            "synthetic corpus and must be re-verified on eval-v0 before being frozen."
        ),
        "grid": rows,
        "sparse_and_correct": [r for r in rows if r["sparse_enough"] and r["correct"]],
    }
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _print(rows, summary["sparse_and_correct"])
    return 0


def _print(rows: list[dict[str, object]], passing: list[dict[str, object]]) -> None:
    header = (
        f"{'cap':>4} {'win':>4} {'ovl':>4} {'pair':>5} | {'edges':>6} {'e/fact':>7} "
        f"{'degree':>7} {'p95':>5} {'max':>4} | {'prec':>6} {'bad':>4}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        flag = "  <-- sparse+correct" if row in passing else ""
        print(
            f"{row['hub_cap']:>4} {row['window_days']:>4} {row['min_overlap']:>4} "
            f"{row['pairwise_cap']:>5} | "
            f"{row['edges']:>6} {row['edges_per_fact']:>7} {row['mean_degree']:>7} "
            f"{row['degree_p95']:>5} {row['max_degree']:>4} | "
            f"{row['precision']:>6} {row['wrong_pair']:>4}{flag}"
        )
    print()
    if passing:
        best = min(passing, key=lambda r: r["mean_degree"])
        print(
            f"sparsest passing configuration: cap={best['hub_cap']} "
            f"window={best['window_days']}d overlap={best['min_overlap']} "
            f"pairwise={best['pairwise_cap']} "
            f"-> degree {best['mean_degree']}, precision {best['precision']}"
        )
        at_defaults = [
            r
            for r in rows
            if r["hub_cap"] == 12 and r["window_days"] == 7 and r["min_overlap"] == 1
            and r["pairwise_cap"] == 3
        ]
        if at_defaults:
            row = at_defaults[0]
            print(
                f"shipped defaults (cap=12 window=7d overlap=1 pairwise=3): "
                f"degree {row['mean_degree']}, precision {row['precision']}"
            )
    else:
        print("no configuration is both sparse (degree <= 3) and correct (precision >= 0.95)")


if __name__ == "__main__":
    raise SystemExit(main())