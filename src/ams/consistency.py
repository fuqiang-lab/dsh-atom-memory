"""Consistency metrics for a memory whose source has been edited (design §9).

P3 asks one question: *after someone edits the original Markdown, is what the system
still says trustworthy?* That question is not answerable from a single number, and the
temptation is to invent one. So the design names five separate counts, and this module
computes each from the stored state rather than from the code that was supposed to
produce it:

``dangling_edge_rate``
    Share of live edges whose cited block no longer exists. Non-zero means the source
    moved under an edge that still claims to be justified by it.
``orphan_active_rate``
    Share of live facts with no live edge at all. They are still correct — they are just
    unreachable by expansion, which is a different kind of failure than being wrong.
``evidence_mismatch_rate``
    Share of facts whose evidence does not resolve against the *current* source.
``tombstone_density``
    Share of facts that are tombstoned. It should only ever rise when a source is
    deleted, so a rising density without deletions is a bug, not housekeeping.
``dirty_subgraph_size``
    How many facts sit within two hops of a fact awaiting repair. This is the input to
    the level-2 decision: a dirty neighbourhood of 5 is a minute of work, of 500 is not.

One design metric is deliberately absent: **query degradation rate**. It is a property
of the retrieval path (how many queries had to fall back to the live path, or came back
short), so computing it from the store would mean reporting a number no query produced.
It belongs to the reflection phase, where there are queries to instrument.

**Why ``evidence_mismatch_rate`` can be ``None``.** A mismatch is a disagreement between
a recorded hash and the current file. Without the current file there is nothing to
disagree with, so the honest report is "not measured". Returning ``0.0`` would let an
unmeasured system pass the P3 gate that exists to detect exactly this.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from ams.edges import dangling_edges, stale_edges, unreferenced_edges
from ams.provenance import BlockState, provenance_metrics
from ams.store import FactStore

# Design §9: 悬空边率目标 < 5%.
DANGLING_GATE = 0.05
# No number in the design for these. They are alarms, not targets: an orphan rate above
# this share means the graph stopped explaining most of the memory, and a dirty
# neighbourhood above this size means level-2 repair is no longer a local operation.
ORPHAN_GATE = 0.30
DIRTY_SUBGRAPH_GATE = 50
# §9 calls level 2 "only the affected 1-2 hop neighbourhood". Same number, same reason.
DIRTY_HOPS = 2

# A mismatch rate above zero is already a governance event (invariant 1); this threshold
# only decides when it stops being a report and becomes a mandatory rebuild.
MISMATCH_GATE = 0.0


class RepairLevel(IntEnum):
    """The three-level repair ladder of design §9, ordered by cost."""

    NONE = 0
    RELINK = 1  # 边重连：局部、秒级
    REEXTRACT = 2  # 脏子图重抽取：中观、分钟级
    REBUILD = 3  # 全量双版本重建：兜底、小时级


@dataclass(frozen=True, slots=True)
class ConsistencyReport:
    """One measurement of the six consistency counts, plus the ratios derived from them."""

    facts: int = 0
    facts_active: int = 0
    edges_active: int = 0
    dangling: int = 0
    unreferenced: int = 0
    stale_pending: int = 0
    orphan_active: int = 0
    dirty_facts: int = 0
    dirty_subgraph: int = 0
    tombstoned: int = 0
    # None means "not measured", which is different from zero. See the module docstring.
    evidence_mismatch_rate: float | None = None
    provenance_coverage: float | None = None

    @property
    def dangling_edge_rate(self) -> float:
        if not self.edges_active:
            return 0.0
        return self.dangling / self.edges_active

    @property
    def orphan_active_rate(self) -> float:
        if not self.facts_active:
            return 0.0
        return self.orphan_active / self.facts_active

    @property
    def tombstone_density(self) -> float:
        if not self.facts:
            return 0.0
        return self.tombstoned / self.facts

    @property
    def unreferenced_edge_rate(self) -> float:
        if not self.edges_active:
            return 0.0
        return self.unreferenced / self.edges_active

    def breaches(self) -> list[str]:
        """Which gates this measurement fails, in the order repair should address them.

        Ordered by the repair ladder rather than by severity: a caller that walks this
        list is walking the cheapest fix first, which is the whole point of having three
        levels instead of one rebuild button.
        """
        failures: list[str] = []
        if self.dangling_edge_rate > DANGLING_GATE:
            failures.append("dangling_edges")
        if self.stale_pending > 0:
            # An edge still claims to be live while an endpoint is not. §9 makes that a
            # ``stale`` note rather than a deletion, so this is the cheapest possible fix
            # and it is the one that keeps expansion from offering a fact it may not use.
            failures.append("stale_edges")
        if self.unreferenced > 0:
            # A write-path defect, not a source-change one: nothing is dangling, an edge
            # was simply written without a citation. Only regenerating the layer fixes it.
            failures.append("unreferenced_edges")
        if self.orphan_active_rate > ORPHAN_GATE:
            failures.append("orphan_active")
        if self.dirty_subgraph > DIRTY_SUBGRAPH_GATE:
            failures.append("dirty_subgraph")
        if self.evidence_mismatch_rate is not None and self.evidence_mismatch_rate > MISMATCH_GATE:
            failures.append("evidence_mismatch")
        return failures

    def levels_needed(self) -> set[RepairLevel]:
        """The rungs that have work, one per breach.

        Separate from ``escalate`` on purpose. A store can have work for two rungs at
        once — an edge whose citation moved (level 1) *and* a source that changed in
        place (level 3) — and repair should run both rather than jump to the expensive
        one because it sorts higher. ``escalate`` answers "how bad", this answers "what
        needs doing".
        """
        needed: set[RepairLevel] = set()
        if self.dangling_edge_rate > DANGLING_GATE:
            needed.add(RepairLevel.RELINK)
        if self.stale_pending > 0:
            needed.add(RepairLevel.RELINK)
        if self.unreferenced > 0:
            needed.add(RepairLevel.REBUILD)
        if self.orphan_active_rate > ORPHAN_GATE or self.dirty_subgraph > DIRTY_SUBGRAPH_GATE:
            needed.add(RepairLevel.REEXTRACT)
        if self.evidence_mismatch_rate is not None and self.evidence_mismatch_rate > MISMATCH_GATE:
            needed.add(RepairLevel.REBUILD)
        return needed

    def escalate(self) -> RepairLevel:
        """The most expensive rung that any breach asks for (design §9 超阈值升级)."""
        needed = self.levels_needed()
        return max(needed) if needed else RepairLevel.NONE

    def as_dict(self) -> dict[str, object]:
        return {
            "facts": self.facts,
            "facts_active": self.facts_active,
            "edges_active": self.edges_active,
            "dangling": self.dangling,
            "dangling_edge_rate": round(self.dangling_edge_rate, 6),
            "unreferenced": self.unreferenced,
            "unreferenced_edge_rate": round(self.unreferenced_edge_rate, 6),
            "stale_pending": self.stale_pending,
            "orphan_active": self.orphan_active,
            "orphan_active_rate": round(self.orphan_active_rate, 6),
            "dirty_facts": self.dirty_facts,
            "dirty_subgraph": self.dirty_subgraph,
            "tombstoned": self.tombstoned,
            "tombstone_density": round(self.tombstone_density, 6),
            "evidence_mismatch_rate": (
                None
                if self.evidence_mismatch_rate is None
                else round(self.evidence_mismatch_rate, 6)
            ),
            "provenance_coverage": (
                None if self.provenance_coverage is None else round(self.provenance_coverage, 6)
            ),
            "breaches": self.breaches(),
            "repair_level": int(self.escalate()),
        }


def audit(
    store: FactStore,
    *,
    current: dict[str, BlockState] | None = None,
) -> ConsistencyReport:
    """Measure every consistency count in one pass.

    ``current`` is the present state of the source blocks. Pass it whenever the source
    files have just been read; omit it when they have not, and the mismatch rate comes
    back as ``None`` instead of a comfortable ``0.0``.
    """
    totals = store.db.connection.execute(
        "SELECT COUNT(*) AS facts,"
        " SUM(lifecycle = 'active' AND validity = 'valid' AND visibility = 'normal')"
        "   AS facts_active,"
        " SUM(visibility = 'tombstoned') AS tombstoned,"
        " SUM(lifecycle = 'active' AND validity = 'invalidated') AS dirty"
        " FROM facts"
    ).fetchone()
    facts = int(totals["facts"] or 0)
    facts_active = int(totals["facts_active"] or 0)
    edges_active = int(
        store.db.connection.execute(
            "SELECT COUNT(*) FROM edges WHERE state = 'active'"
        ).fetchone()[0]
    )
    dirty_facts = int(totals["dirty"] or 0)

    mismatch: float | None = None
    coverage: float | None = None
    if current is not None:
        measured = provenance_metrics(store, current)
        mismatch = measured["evidence_mismatch_rate"]
        coverage = measured["provenance_coverage"]

    return ConsistencyReport(
        facts=facts,
        facts_active=facts_active,
        edges_active=edges_active,
        dangling=len(dangling_edges(store)),
        unreferenced=len(unreferenced_edges(store)),
        stale_pending=len(stale_edges(store)),
        orphan_active=_orphan_active(store),
        dirty_facts=dirty_facts,
        dirty_subgraph=_dirty_subgraph(store),
        tombstoned=int(totals["tombstoned"] or 0),
        evidence_mismatch_rate=mismatch,
        provenance_coverage=coverage,
    )


def _orphan_active(store: FactStore) -> int:
    """Live facts that no live edge touches.

    Counted rather than inferred from the mean degree: a graph can have a healthy mean
    degree and still leave a third of the memory disconnected, and it is the disconnected
    part that never shows up in an expansion.
    """
    return int(
        store.db.connection.execute(
            "SELECT COUNT(*) FROM facts f WHERE f.lifecycle = 'active'"
            " AND f.validity = 'valid' AND f.visibility = 'normal'"
            " AND NOT EXISTS (SELECT 1 FROM edges e WHERE e.state = 'active'"
            "   AND (e.src_fact = f.id OR e.dst_fact = f.id))"
        ).fetchone()[0]
    )


def _dirty_subgraph(store: FactStore) -> int:
    """How many facts sit within ``DIRTY_HOPS`` of a fact awaiting repair.

    Uses a recursive CTE bounded by depth, not by a node budget. The bound is what keeps
    an accidental cycle from turning the metric itself into a hang — a consistency check
    that can hang is worse than no consistency check.
    """
    row = store.db.connection.execute(
        f"""
        WITH RECURSIVE seed(id) AS (
            SELECT id FROM facts
            WHERE lifecycle = 'active' AND validity = 'invalidated'
        ),
        walk(id, depth) AS (
            SELECT id, 0 FROM seed
            UNION
            SELECT CASE WHEN e.src_fact = w.id THEN e.dst_fact ELSE e.src_fact END,
                   w.depth + 1
            FROM walk w
            JOIN edges e ON (e.src_fact = w.id OR e.dst_fact = w.id)
            WHERE e.state = 'active' AND w.depth < {DIRTY_HOPS}
        )
        SELECT COUNT(DISTINCT id) FROM walk
        """
    ).fetchone()
    return int(row[0])


def dirty_fact_ids(store: FactStore) -> list[str]:
    """The facts a level-2 rebuild has to re-extract, deterministically ordered.

    Returned neighbours-inclusive in the metric above, but as a *seed set* here: the
    repair passes the seeds to the generator, which does its own neighbourhood walk.
    """
    rows = store.db.connection.execute(
        "SELECT id FROM facts WHERE lifecycle = 'active' AND validity = 'invalidated'"
        " ORDER BY valid_from, statement, id"
    ).fetchall()
    return [row["id"] for row in rows]
