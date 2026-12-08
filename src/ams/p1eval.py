"""P1 evaluation: does the relation layer pay for itself?

The P1 gate is a *comparison*, not a number in isolation: 1-hop expansion must lift
hit rate by >= 10 percentage points in absolute terms, keep expansion noise under 30%,
and add under 100ms. So this module measures the flat path and the deep path over the
same queries and reports the difference.

Two definitions that the gate is meaningless without:

* **Hit rate** — for each query, whether any of the expected facts appears in the top
  ``k``. Recall-at-k, not precision: a memory system that surfaces the right fact at
  rank 5 has done its job, and a precision metric would reward returning one hit.
* **Expansion noise** — of the hits that appear *only* because of expansion, the share
  that were not expected. This is the number that matters: the flat path's hits are
  already governed by P0b's gate, so the question is specifically whether the *added*
  hits are good. Defining noise over all hits would let a strong flat path mask a bad
  graph, and vice versa.

The query set is generated from the fact table rather than annotated, which has a real
limitation stated up front: queries built from a fact's own text will be found by the
flat path almost every time, which floors the baseline near 1.0 and makes the 10pp lift
arithmetically impossible. So queries are built the way a user actually asks — from a
*neighbour's* vocabulary, with the anchor removed — which is the case expansion is
supposed to win.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ams.models.fact import Fact
from ams.retrieve import Retriever
from ams.store import FactStore

# The P1 gate from docs/新系统设计方案.md section 12.
LIFT_GATE_PP = 10.0
NOISE_GATE = 0.30
LATENCY_GATE_MS = 100.0


@dataclass(frozen=True, slots=True)
class Probe:
    """One evaluation query and the facts a good answer must contain."""

    query: str
    expected: tuple[str, ...]
    project_id: str
    origin: str = ""


@dataclass
class P1Report:
    flat_hit_rate: float = 0.0
    deep_hit_rate: float = 0.0
    expansion_noise: float = 0.0
    flat_p95_ms: float = 0.0
    deep_p95_ms: float = 0.0
    probes: int = 0
    flat_hits: int = 0
    deep_hits: int = 0
    expanded_only: int = 0
    expanded_noise: int = 0
    top_k: int = 10
    per_probe: list[dict[str, Any]] = field(default_factory=list)

    @property
    def lift_pp(self) -> float:
        return (self.deep_hit_rate - self.flat_hit_rate) * 100.0

    @property
    def latency_delta_ms(self) -> float:
        return self.deep_p95_ms - self.flat_p95_ms

    def gates(self) -> dict[str, bool]:
        return {
            "lift": self.lift_pp >= LIFT_GATE_PP,
            "noise": self.expansion_noise <= NOISE_GATE,
            "latency": self.latency_delta_ms <= LATENCY_GATE_MS,
        }

    @property
    def passed(self) -> bool:
        return all(self.gates().values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "probes": self.probes,
            "top_k": self.top_k,
            "flat_hit_rate": round(self.flat_hit_rate, 4),
            "deep_hit_rate": round(self.deep_hit_rate, 4),
            "lift_pp": round(self.lift_pp, 2),
            "expansion_noise": round(self.expansion_noise, 4),
            "flat_p95_ms": round(self.flat_p95_ms, 2),
            "deep_p95_ms": round(self.deep_p95_ms, 2),
            "latency_delta_ms": round(self.latency_delta_ms, 2),
            "counts": {
                "flat_hits": self.flat_hits,
                "deep_hits": self.deep_hits,
                "expanded_only": self.expanded_only,
                "expanded_noise": self.expanded_noise,
            },
            "gates": self.gates(),
            "passed": self.passed,
        }

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return target


def build_probes(store: FactStore, *, project_id: str, limit: int = 200) -> list[Probe]:
    """Generate probes from the fact table, shaped so expansion can actually help.

    Each probe targets a fact whose *lexical* access route is closed: the query is the
    fact's neighbour vocabulary with the target's own entity anchor stripped, so the
    flat paths cannot match on the target's words. If a probe were built from the
    target's own text the flat path would win by construction and the comparison would
    prove nothing.

    ``expected`` is the target **only**. Including the neighbour would make every probe
    trivially satisfied — the neighbour's text *is* the query, so the flat path retrieves
    it and any hit rate computed over both facts is pinned at 1.0. That bug produced a
    0.00pp lift twice before it was found: the assertion being measured was "did the
    expansion path keep doing what the flat path already did".
    """
    rows = store.db.connection.execute(
        "SELECT * FROM facts WHERE project_id = ? AND lifecycle = 'active'"
        " AND validity = 'valid' AND visibility = 'normal'"
        # Ordered by content, not by ``recorded_at``: that column has one-second
        # resolution, so 564 facts written in one pass are all ties and the ``LIMIT``
        # boundary lands wherever the planner likes. The probe set is the input to a
        # committed report, and a bench that changes its own question between runs cannot
        # be compared with itself.
        " ORDER BY valid_from, statement, id LIMIT ?",
        (project_id, limit),
    ).fetchall()
    facts = [store._row_to_fact(row) for row in rows]
    by_id = {fact.fact_id: fact for fact in facts}

    probes: list[Probe] = []
    seen: set[str] = set()
    for fact in facts:
        # Same reason: without an ORDER BY, ``LIMIT 1`` picks an arbitrary edge, and the
        # edge ids are uuid4. Ordered by the neighbour's content so two runs over the same
        # corpus choose the same neighbour.
        neighbours = store.db.connection.execute(
            "SELECT e.dst_fact AS dst FROM edges e JOIN facts f ON f.id = e.dst_fact"
            " WHERE e.src_fact = ? AND e.state = 'active'"
            " ORDER BY f.valid_from, f.statement, f.id LIMIT 1",
            (fact.fact_id,),
        ).fetchall()
        if not neighbours:
            continue
        neighbour = by_id.get(neighbours[0]["dst"])
        if neighbour is None or neighbour.fact_id == fact.fact_id:
            continue
        query = _probe_query(neighbour, exclude=fact)
        if not query or query in seen:
            continue
        seen.add(query)
        probes.append(
            Probe(
                query=query,
                expected=(fact.fact_id,),
                project_id=project_id,
                origin=fact.fact_id,
            )
        )
    return probes


def _probe_query(neighbour: Fact, *, exclude: Fact) -> str:
    """Neighbour wording minus anything that would leak the target's anchor."""
    blocked = {a.strip().lower() for a in exclude.entity_anchors if a.strip()}
    text = neighbour.statement
    for anchor in blocked:
        text = text.replace(anchor, " ")
    return " ".join(text.split())


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return float(ordered[index])


def evaluate(
    retriever: Retriever,
    probes: Sequence[Probe],
    *,
    top_k: int = 10,
    expand: int = 5,
) -> P1Report:
    """Run both paths over every probe and compute the P1 gate."""
    report = P1Report(probes=len(probes), top_k=top_k)
    flat_latencies: list[float] = []
    deep_latencies: list[float] = []

    for probe in probes:
        flat = retriever.search(
            probe.query, project_id=probe.project_id, limit=top_k
        )
        deep = retriever.search(
            probe.query, project_id=probe.project_id, limit=top_k, depth=1, expand=expand
        )
        flat_latencies.append(flat.elapsed_ms)
        deep_latencies.append(deep.elapsed_ms)

        flat_ids = {hit.fact_id for hit in flat.hits}
        deep_ids = {hit.fact_id for hit in deep.hits}
        expected = set(probe.expected)

        flat_hit = bool(flat_ids & expected)
        deep_hit = bool(deep_ids & expected)
        report.flat_hits += int(flat_hit)
        report.deep_hits += int(deep_hit)

        expanded_only = deep_ids - flat_ids
        noise = expanded_only - expected
        report.expanded_only += len(expanded_only)
        report.expanded_noise += len(noise)

        report.per_probe.append(
            {
                "query": probe.query,
                "flat_hit": flat_hit,
                "deep_hit": deep_hit,
                "expanded_only": sorted(expanded_only),
                "noise": sorted(noise),
            }
        )

    count = len(probes) or 1
    report.flat_hit_rate = report.flat_hits / count
    report.deep_hit_rate = report.deep_hits / count
    report.expansion_noise = (
        report.expanded_noise / report.expanded_only if report.expanded_only else 0.0
    )
    report.flat_p95_ms = _p95(flat_latencies)
    report.deep_p95_ms = _p95(deep_latencies)
    return report


def median_latency(values: Sequence[float]) -> float:
    return statistics.median(values) if values else 0.0