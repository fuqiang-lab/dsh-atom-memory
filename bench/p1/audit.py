"""P1 (C): edge quality audit on the synthetic corpus.

Answers "are the generated edges correct" using the corpus's own contradicting-pair
labels as an independent negative set. A contradiction is a pair that must never be
joined by an equivalence edge: the two facts disagree, which is exactly why both exist.

Run: ``PYTHONPATH=src python bench/p1/audit.py``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bench" / "p1"))

from ams.edgeaudit import audit_edges
from ams.edges import EdgeGenerator, mark_stale
from ams.store import FactStore
from ams.storage.db import open_database

from run import CORPUS, PROJECT, REPORT, load_labels, seed

TARGET = REPORT / "synthetic-v0-edge-audit.json"

# §12's revised P1 gate. Precision is measured against the corpus's contradiction labels:
# a pair that disagrees must never be joined by an equivalence edge.
PRECISION_GATE = 0.95
MEAN_DEGREE_GATE = 3.0


def measure() -> dict:
    """Run the audit and evaluate the gate. Separated from ``main`` for ``bench/check.py``."""
    payload = json.loads(CORPUS.read_text(encoding="utf-8"))
    labels = load_labels()
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        db = open_database(Path(tmp) / "audit.sqlite3")
        try:
            store = FactStore(db)
            mapping = seed(store, labels)
            report = EdgeGenerator(store).generate()

            # Contradiction labels name *synthetic* ids; map to real fact ids.
            pairs: list[tuple[str, str]] = []
            for pair in payload.get("contradiction_pairs", []):
                a, b = (mapping.get(pid) for pid in pair)
                if a and b:
                    pairs.append((a, b))

            audit = audit_edges(store, forbidden_pairs=pairs)
            document = audit.to_dict()
            gates = {
                "edge_precision": {
                    "value": round(document["precision"], 4),
                    "target": f">= {PRECISION_GATE}",
                    "pass": document["precision"] >= PRECISION_GATE,
                },
                "before_direction_errors": {
                    "value": document["wrong_direction"],
                    "target": "== 0",
                    "pass": document["wrong_direction"] == 0,
                },
                "mean_degree": {
                    "value": round(document["mean_degree"], 4),
                    "target": f"<= {MEAN_DEGREE_GATE}",
                    "pass": document["mean_degree"] <= MEAN_DEGREE_GATE,
                },
                "dangling_edges": {
                    "value": document["dangling"],
                    "target": "== 0",
                    "pass": document["dangling"] == 0,
                },
            }
            return {
                "corpus": "synthetic-v0",
                "counts_toward_gate": True,
                "note": (
                    "Measures whether generated edges are correct. Does NOT measure "
                    "whether expansion improves retrieval; see bench/p1/README.md."
                ),
                "generated": report.to_dict(),
                "label_pairs": len(pairs),
                "stale_edges": mark_stale(store),
                "audit": document,
                "gates": gates,
                "all_gates_pass": all(gate["pass"] for gate in gates.values()),
            }
        finally:
            db.close()


def main() -> int:
    summary = measure()
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _print(summary)
    return 0 if summary["all_gates_pass"] else 1


def _print(summary: dict) -> None:
    audit = summary["audit"]
    print(f"facts                : {audit['facts']}")
    print(f"edges                : {audit['edges']}  {audit['per_type']}")
    print(f"labelled negative prs: {summary['label_pairs']}")
    print()
    print(f"edges checked        : {audit['checked_against_labels']}")
    print(f"wrong pair           : {audit['wrong_pair']}")
    print(f"wrong direction      : {audit['wrong_direction']}")
    print(f"precision            : {audit['precision']:.4f}")
    print()
    print(f"mean degree          : {audit['mean_degree']}")
    print(f"degree p95           : {audit['degree_p95']}")
    print(f"max degree           : {audit['max_degree']}")
    print(f"dangling             : {audit['dangling']}")
    print(f"unreferenced         : {audit['unreferenced']}")
    print()
    for name, gate in summary["gates"].items():
        mark = "PASS" if gate["pass"] else "FAIL"
        print(f"  {mark}  {name:24} {gate['value']}  (target {gate['target']})")
    print()
    print("P1 edge gates passed" if summary["all_gates_pass"] else "P1 EDGE GATES FAILED")
    print()
    if audit["samples"]:
        print("samples:")
        for sample in audit["samples"][:5]:
            print(f"  {sample['verdict']:16} {sample['etype']:12} {sample['reason']}")


if __name__ == "__main__":
    raise SystemExit(main())