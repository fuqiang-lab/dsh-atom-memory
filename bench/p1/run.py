"""P1 driver: build the synthetic corpus, generate edges, run the flat/deep comparison.

Run: ``PYTHONPATH=src python bench/p1/run.py``

This is a *mechanical* comparison. It answers "does 1-hop expansion retrieve more of
what should be retrieved, at acceptable noise and latency" on a corpus whose ground
truth is known. It does not answer "is the extraction good" — that is P0a's eval-v0 and
still needs human annotation.
"""

from __future__ import annotations

import json
import logging
import statistics
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ams.edges import EdgeGenerator, dangling_edges, mark_stale
from ams.index import Indexer
from ams.lifecycle import activate
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.p1eval import build_probes, evaluate
from ams.retrieve import Retriever
from ams.storage.db import open_database
from ams.store import FactStore, build_fact

logger = logging.getLogger("p1")

CORPUS = ROOT / "bench" / "synth" / "data" / "synthetic-v0.json"
REPORT = ROOT / "bench" / "p1" / "reports"

PROJECT = "synthetic"


class HashingEmbedder:
    """Feature-hashed bag of words.

    A real embedding model would be better, but the P1 question is whether *edges* add
    recall relative to the flat path, and both paths use the same recall. Holding the
    embedder fixed and cheap keeps the comparison about the graph. The dimension is
    large enough that collision similarity stays below the retrieval floor.
    """

    dim = 2048

    def __call__(self, texts):
        from ams.text import tokenize

        out = []
        for text in texts:
            vector = [0.0] * self.dim
            for token in tokenize(text):
                vector[zlib.crc32(token.encode("utf-8")) % self.dim] += 1.0
            norm = sum(v * v for v in vector) ** 0.5 or 1.0
            out.append([v / norm for v in vector])
        return out


def load_labels() -> list[dict]:
    payload = json.loads(CORPUS.read_text(encoding="utf-8"))
    return payload["labels"]


def seed(store: FactStore, labels: list[dict]) -> dict[str, str]:
    """Write every usable label as a fact, returning synthetic id -> fact id."""
    by_session_day = {f"sess{index:04d}": index for index in range(100)}
    mapping: dict[str, str] = {}
    for label in labels:
        if label.get("ambiguity") == "debatable":
            continue
        source = label["sources"][0] if label["sources"] else ""
        session = source.split("-")[0]
        # Each session is one day apart, matching how the corpus was rendered.
        offset = by_session_day.get(session, 0)
        day = f"2026-12-{8 + offset:02d}" if offset < 24 else f"2027-01-{offset - 23:02d}"
        fact = build_fact(
            statement=label["statement"],
            sources=(
                FactSource(
                    file_path=f"sessions/{session}.md",
                    block_id=source or f"blk-{label['synthetic_fact_id']}",
                    block_hash="h",
                    char_start=0,
                    char_end=max(1, len(label["statement"])),
                ),
            ),
            project_id=PROJECT,
            fact_type=FactType(label["fact_type"]),
            attributed_to=AttributedTo(label["attributed_to"]),
            subject=label.get("subject", ""),
            predicate=label.get("predicate", ""),
            object_=label.get("object", ""),
            valid_from=day,
            entity_anchors=_anchors(label),
        )
        result = store.add(fact)
        mapping[label["synthetic_fact_id"]] = result.fact.fact_id
    return mapping


def _anchors(label: dict) -> tuple[str, ...]:
    anchors = [label.get("subject", ""), label.get("object", "")]
    return tuple(a for a in anchors if a)


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    labels = load_labels()
    with tempfile.TemporaryDirectory() as tmp:
        db = open_database(Path(tmp) / "p1.sqlite3")
        try:
            store = FactStore(db)
            mapping = seed(store, labels)
            facts = store.count(project_id=PROJECT)

            generator = EdgeGenerator(store)
            report = generator.generate()

            indexer = Indexer(store, embedder=HashingEmbedder())
            indexer.repair()
            retriever = Retriever(store, indexer=indexer)

            probes = build_probes(store, project_id=PROJECT, limit=400)
            result = evaluate(retriever, probes, top_k=10, expand=5)

            summary = {
                "corpus": "synthetic-v0",
                "counts_toward_gate": False,
                "facts": facts,
                "edges": report.to_dict(),
                "dangling_edges": len(dangling_edges(store)),
                "stale_edges": mark_stale(store),
                "probes": len(probes),
                "p1": result.to_dict(),
            }
            REPORT.mkdir(parents=True, exist_ok=True)
            target = REPORT / "synthetic-v0-p1.json"
            target.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

            _print(summary)
            return 0 if result.passed else 1
        finally:
            db.close()


def _print(summary: dict) -> None:
    p1 = summary["p1"]
    print(f"facts           : {summary['facts']}")
    print(f"edges           : {summary['edges']['written']} {summary['edges']['by_type']}")
    print(f"dangling edges  : {summary['dangling_edges']}")
    print(f"probes          : {summary['probes']}")
    print()
    print(f"flat hit rate   : {p1['flat_hit_rate']:.4f}")
    print(f"deep hit rate   : {p1['deep_hit_rate']:.4f}")
    print(f"lift            : {p1['lift_pp']:+.2f} pp   (gate: >= 10pp)")
    print(f"expansion noise : {p1['expansion_noise']:.4f}  (gate: <= 0.30)")
    print(f"latency flat P95: {p1['flat_p95_ms']:.2f} ms")
    print(f"latency deep P95: {p1['deep_p95_ms']:.2f} ms")
    print(f"latency delta   : {p1['latency_delta_ms']:+.2f} ms  (gate: <= 100ms)")
    print()
    print("gates:", json.dumps(p1["gates"], ensure_ascii=False))
    print("P1 PASSED" if p1["passed"] else "P1 NOT PASSED")


if __name__ == "__main__":
    raise SystemExit(main())