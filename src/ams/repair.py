"""The three-level repair ladder (design §9).

§9 gives repair three levels and one ordering rule — cheapest first, escalate when the
consistency metrics stay over their thresholds — plus two prohibitions:

    **修复幂等**
    **不允许"修复失败就删边"**

Both prohibitions are structural here rather than documented. Idempotence comes from
escalation being *measured*, not remembered: repair recomputes the consistency report at
the end, and a second run over a healed store finds nothing over threshold and does
nothing. "Do not delete edges on failure" comes from level 1 never deleting anything and
levels 2–3 running inside a snapshot, so a failure reverts rather than prunes.

What each level actually does:

``RELINK`` (秒级)
    Re-point edges whose cited block vanished at a block that still exists, and mark
    edges whose endpoints stopped being live as ``stale``. Deletes nothing.

``REEXTRACT`` (分钟级)
    Return recoverable facts to ``valid``, wake the stale edges that touches, and
    re-derive the generated layer around that neighbourhood. Deletes nothing.

    This level cannot invent content. Re-extracting *text* is the operator's job —
    ``rebuild_log.trigger='manual_note'`` — because it needs an extractor run against a
    corrected block. What is automatic is the consequence: once a block is intact again,
    the facts citing it are usable and the edges around them can be re-derived. The order
    matters; re-deriving a graph around still-invalid facts would produce edges the
    reader is not allowed to rely on.

``REBUILD`` (小时级)
    Regenerate every generated edge from scratch, in one transaction. §9 asks for two
    versions with an atomic switch; that is what a single write transaction is. Readers
    on WAL keep seeing the old graph until COMMIT, and a failure rolls back to it.

**Recorded observations are never re-derived.** ``contradicts`` and ``supersedes`` say
"the store saw these two facts disagree" and "an operator replaced one with another".
No amount of re-derivation can rediscover a supersession, so ``REGENERABLE_TYPES`` is the
two types the generator can actually propose — not every type it is allowed to write.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ams.consistency import (
    DIRTY_HOPS,
    ConsistencyReport,
    RepairLevel,
    audit,
    dirty_fact_ids,
)
from ams.edges import EdgeGenerator, mark_stale
from ams.lifecycle import Transition
from ams.models.fact import Validity
from ams.provenance import BlockState, queue_operator_review, verify_fact
from ams.rebuild import begin, commit, rollback
from ams.store import FactStore

# Exactly the types EdgeGenerator.propose_* can emit. ``supersedes`` is in
# edges.GENERATED_TYPES because the generator may write one, but no proposer derives it
# from content, so deleting and re-deriving would lose every supersession ever recorded.
REGENERABLE_TYPES = ("same_entity", "before")


@dataclass
class RepairReport:
    """What repair did, measured before and after.

    ``changed`` is derived from the counters rather than stored, so a report that did
    nothing cannot accidentally claim otherwise.
    """

    level: RepairLevel = RepairLevel.NONE
    attempts: list[RepairLevel] = field(default_factory=list)
    relinked: int = 0
    stale_marked: int = 0
    reactivated: int = 0
    rewoken: int = 0
    regenerated: int = 0
    unrepairable: int = 0
    resolved: bool = True
    rebuild_ids: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    before: ConsistencyReport = field(default_factory=ConsistencyReport)
    after: ConsistencyReport = field(default_factory=ConsistencyReport)

    @property
    def changed(self) -> bool:
        """Whether the memory is different. Recording that repair ran is not a change."""
        return bool(
            self.relinked
            or self.stale_marked
            or self.reactivated
            or self.rewoken
            or self.regenerated
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "level": int(self.level),
            "attempts": [int(level) for level in self.attempts],
            "relinked": self.relinked,
            "stale_marked": self.stale_marked,
            "reactivated": self.reactivated,
            "rewoken": self.rewoken,
            "regenerated": self.regenerated,
            "unrepairable": self.unrepairable,
            "changed": self.changed,
            "resolved": self.resolved,
            "rebuild_ids": list(self.rebuild_ids),
            "notes": list(self.notes),
            "before": self.before.as_dict(),
            "after": self.after.as_dict(),
        }


def repair(
    store: FactStore,
    *,
    current: dict[str, BlockState] | None = None,
    max_level: RepairLevel = RepairLevel.RELINK,
    trigger: str = "auto_escalation",
    force_level: RepairLevel | None = None,
) -> RepairReport:
    """Run as much of the ladder as the caller is allowed to authorise.

    The default stops at level 1, and that default is the design talking. G5 is explicit
    that invalidation is automatic and rebuilding is not, and §9 names exactly two entry
    points for re-extraction — a human correcting the source, and a human confirming the
    governance queue. Reactivating facts or regenerating the graph on a timer would
    recreate the silent-absorb failure G5 exists to prevent.

    So automatic repair fixes what carries no meaning: a citation pointed at a block that
    moved, an edge that says "live" about a dead endpoint. Anything beyond that is
    escalated to the operator queue, which is what §9's "超阈值自动升级修复级别并告警"
    describes — escalate and alarm, not escalate and act.
    """
    report = RepairReport(before=audit(store, current=current))
    authorised = trigger == "operator_confirm"
    level = force_level if force_level is not None else _start_level(report.before, authorised)

    while level is not RepairLevel.NONE and level <= max_level:
        report.attempts.append(level)
        report.level = level
        if level is RepairLevel.RELINK:
            _relink(store, report)
        elif level is RepairLevel.REEXTRACT:
            _reextract(store, report, current=current, trigger=trigger)
        else:
            _rebuild(store, report, trigger=trigger)

        report.after = audit(store, current=current)
        if force_level is not None:
            break
        level = _climb(report.after, level, authorised)

    if not report.attempts:
        report.after = report.before
    report.resolved = not report.after.breaches()
    if not report.resolved:
        report.notes.append("repair left breaches open: " + ", ".join(report.after.breaches()))
        queued = _queue_for_operator(store, report)
        if queued:
            report.notes.append(f"queued {queued} fact(s) for operator review")
    return report


def operator_repair(
    store: FactStore,
    *,
    current: dict[str, BlockState] | None = None,
    level: RepairLevel | None = None,
    max_level: RepairLevel = RepairLevel.REBUILD,
) -> RepairReport:
    """The same ladder with a human's authority behind it, so levels 2 and 3 may run.

    ``level`` forces a specific rung, which is how an operator asks for a full rebuild
    even when nothing is over threshold — after a bulk import, for instance. Left as
    ``None``, the ladder starts where the consistency metrics say it should.
    """
    return repair(
        store,
        current=current,
        max_level=max_level,
        trigger="operator_confirm",
        force_level=level,
    )


def _start_level(report: ConsistencyReport, authorised: bool) -> RepairLevel:
    level = report.escalate()
    if not authorised:
        return level
    if report.dirty_facts and level < RepairLevel.REEXTRACT:
        # An operator-confirmed repair starts at level 2 when facts are waiting to be
        # recovered: it is the only rung that can return them to ``valid``, and leaving
        # them there while measuring zero breaches would mean never recovering anything.
        return RepairLevel.REEXTRACT
    if level is RepairLevel.NONE and report.breaches():
        # Something is wrong that no metric a repair rung acts on. The operator asked to
        # fix it, so start the big hammer; the loop stops as soon as it stops helping.
        return RepairLevel.REBUILD
    return level


def _climb(report: ConsistencyReport, level: RepairLevel, authorised: bool) -> RepairLevel:
    """The next rung, or ``NONE`` when climbing further would only repeat work."""
    if not report.breaches():
        return RepairLevel.NONE
    following = report.escalate()
    if following is not RepairLevel.NONE and following > level:
        return following
    if authorised and level < RepairLevel.REBUILD:
        return RepairLevel(level + 1)
    # No metric is over threshold that this rung or a higher one can move. What is left
    # needs a human: a source changed in place, or an edge written with no citation.
    return RepairLevel.NONE


def _queue_for_operator(store: FactStore, report: RepairReport) -> int:
    """Leave one pending governance entry naming the facts a human must look at.

    Idempotent on purpose: repair is expected to be re-run, and a queue that grows by one
    entry per run is a queue nobody will read.
    """
    affected = sorted(
        set(dirty_fact_ids(store))
        | {
            row["src_fact"]
            for row in store.db.connection.execute(
                "SELECT src_fact FROM edges e WHERE e.state = 'active'"
                " AND (e.evidence_ref IS NULL OR e.evidence_ref = ''"
                " OR e.evidence_ref NOT IN (SELECT block_id FROM fact_sources))"
            ).fetchall()
        }
    )
    if not affected:
        return 0
    reason = "consistency: " + ",".join(report.after.breaches())
    existing = store.db.connection.execute(
        "SELECT 1 FROM rebuild_log WHERE finished_at IS NULL AND result = 'pending'"
        " AND reason = ? LIMIT 1",
        (reason,),
    ).fetchone()
    if existing:
        return 0
    queue_operator_review(store, fact_ids=affected, reason=reason)
    return len(affected)


# ------------------------------------------------------------------- level one


def _relink(store: FactStore, report: RepairReport) -> None:
    """Re-point citations at blocks that exist; mark edges of dead endpoints stale.

    Relinking is a repair, not an invention: the replacement block is read from the
    edge's own endpoints, which is where the edge got its evidence in the first place.
    An edge with no such block stays exactly where it is and is counted as unrepairable.
    """
    for edge in _unresolved_edges(store):
        replacement = _first_live_block(store, (edge["src_fact"], edge["dst_fact"]))
        if not replacement:
            report.unrepairable += 1
            continue
        if replacement == edge["evidence_ref"]:
            continue
        with store.db.transaction() as connection:
            connection.execute(
                "UPDATE edges SET evidence_ref = ? WHERE id = ?", (replacement, edge["id"])
            )
        report.relinked += 1

    report.stale_marked = mark_stale(store)


def _unresolved_edges(store: FactStore) -> list:
    return store.db.connection.execute(
        "SELECT e.id, e.src_fact, e.dst_fact, e.evidence_ref FROM edges e"
        " WHERE e.state = 'active' AND (e.evidence_ref IS NULL OR e.evidence_ref = ''"
        " OR e.evidence_ref NOT IN (SELECT block_id FROM fact_sources))"
        " ORDER BY e.id"
    ).fetchall()


def _first_live_block(store: FactStore, fact_ids: tuple[str, ...]) -> str:
    """The earliest block that still exists among the edge's endpoints.

    An empty string means neither endpoint has any provenance, which is not something
    relinking can fix — the edge was written from facts that had no evidence to begin
    with, and only a full re-derivation has a chance of producing a citeable one.
    """
    for fact_id in fact_ids:
        for source in store.sources(fact_id):
            return source.block_id
    return ""


# ------------------------------------------------------------------- level two


def _reextract(
    store: FactStore,
    report: RepairReport,
    *,
    current: dict[str, BlockState] | None,
    trigger: str,
) -> None:
    """Return recoverable facts to ``valid``, then re-derive their neighbourhood."""
    seeds = dirty_fact_ids(store)
    if not seeds:
        report.notes.append("level 2: no dirty facts to re-extract")
        return

    scope = _neighbourhood(store, seeds)
    handle = begin(
        store,
        trigger=trigger,
        level=int(RepairLevel.REEXTRACT),
        scope=f"dirty:{len(seeds)}",
        fact_ids=scope,
    )
    try:
        if current is None:
            report.notes.append(
                "level 2: no current source supplied, so invalidated facts cannot be"
                " verified and were left alone"
            )
        else:
            report.reactivated = _reactivate(store, seeds, current)
        report.rewoken = _rewaken(store, scope)
        report.regenerated = _regenerate(store, scope)
    except Exception as exc:
        # Revert rather than prune. §9 is explicit that a failed repair does not get to
        # delete its edges, and abandonment is how that promise is kept.
        rollback(store, handle.rebuild_id, reason=f"level 2 failed: {exc}")
        report.notes.append(f"level 2 reverted: {exc}")
        return
    commit(store, handle)
    report.rebuild_ids.append(handle.rebuild_id)


def _reactivate(store: FactStore, fact_ids: list[str], current: dict[str, BlockState]) -> int:
    """Validity invalidated -> valid, only where the source supports the fact again."""
    restored = 0
    for fact_id in fact_ids:
        if not verify_fact(store, fact_id, current):
            continue
        fact = store.get(fact_id)
        if fact is None:
            continue
        moved = Transition(validity=Validity.VALID).apply(fact)
        with store.db.transaction() as connection:
            connection.execute(
                "UPDATE facts SET validity = ? WHERE id = ?", (str(moved.validity), fact_id)
            )
        restored += 1
    return restored


def _rewaken(store: FactStore, scope: list[str]) -> int:
    """Mark stale edges active again where both endpoints are live once more.

    The inverse of ``edges.mark_stale``. A stale edge is a note that an endpoint was not
    usable; once it is, keeping the note would leave a fact connected and unreachable,
    which shows up as an orphan in the next consistency pass. Rows whose active twin
    already exists are left alone: the unique index permits one live edge per pair and
    type, and which of two duplicates to keep is not a decision worth automating.
    """
    if not scope:
        return 0
    marks = _placeholders(len(scope))
    with store.db.transaction() as connection:
        cursor = connection.execute(
            f"""
            UPDATE edges SET state = 'active'
            WHERE state = 'stale'
              AND (src_fact IN ({marks}) OR dst_fact IN ({marks}))
              AND EXISTS (SELECT 1 FROM facts s WHERE s.id = edges.src_fact
                          AND s.lifecycle = 'active' AND s.validity = 'valid'
                          AND s.visibility = 'normal')
              AND EXISTS (SELECT 1 FROM facts d WHERE d.id = edges.dst_fact
                          AND d.lifecycle = 'active' AND d.validity = 'valid'
                          AND d.visibility = 'normal')
              AND NOT EXISTS (SELECT 1 FROM edges live
                              WHERE live.src_fact = edges.src_fact
                                AND live.dst_fact = edges.dst_fact
                                AND live.etype = edges.etype
                                AND live.state = 'active')
            """,
            (*scope, *scope),
        )
        return cursor.rowcount or 0


def _neighbourhood(store: FactStore, seeds: list[str]) -> list[str]:
    """The seeds plus everything within ``DIRTY_HOPS``, deterministically ordered."""
    rows = store.db.connection.execute(
        f"""
        WITH RECURSIVE walk(id, depth) AS (
            SELECT id, 0 FROM facts WHERE id IN ({_placeholders(len(seeds))})
            UNION
            SELECT CASE WHEN e.src_fact = w.id THEN e.dst_fact ELSE e.src_fact END,
                   w.depth + 1
            FROM walk w
            JOIN edges e ON (e.src_fact = w.id OR e.dst_fact = w.id)
            WHERE e.state = 'active' AND w.depth < {DIRTY_HOPS}
        )
        SELECT DISTINCT f.id AS id FROM walk JOIN facts f ON f.id = walk.id
        ORDER BY f.valid_from, f.statement, f.id
        """,
        tuple(seeds),
    ).fetchall()
    return [row["id"] for row in rows]


# ----------------------------------------------------------------- level three


def _rebuild(store: FactStore, report: RepairReport, *, trigger: str) -> None:
    """Regenerate the whole generated layer inside one transaction.

    The transaction is the atomic switch: readers on WAL see the previous graph until it
    commits, and anything raising inside it leaves that previous graph in place.
    """
    handle = begin(
        store, trigger=trigger, level=int(RepairLevel.REBUILD), scope="all", fact_ids=None
    )
    before = _edge_fingerprint(store)
    try:
        with store.db.transaction():
            report.regenerated = _regenerate(store, None)
    except Exception as exc:
        rollback(store, handle.rebuild_id, reason=f"level 3 failed: {exc}")
        report.notes.append(f"level 3 reverted: {exc}")
        return
    commit(store, handle)
    report.rebuild_ids.append(handle.rebuild_id)
    if _edge_fingerprint(store) == before:
        # The rebuild deleted and re-derived the same graph. Reporting that as "changed"
        # would make every run of repair look productive and make idempotence unprovable.
        report.regenerated = 0


def _edge_fingerprint(store: FactStore) -> frozenset[tuple[str, str, str, str, str]]:
    rows = store.db.connection.execute(
        "SELECT src_fact, dst_fact, etype, state, COALESCE(evidence_ref, '') AS ref FROM edges"
    ).fetchall()
    return frozenset(
        (row["src_fact"], row["dst_fact"], row["etype"], row["state"], row["ref"]) for row in rows
    )


def _regenerate(store: FactStore, fact_ids: list[str] | None) -> int:
    """Re-derive generated edges: everything for ``None``, one neighbourhood otherwise.

    The full path deletes first, because a full re-derivation is the definition of "make
    this match what the facts now support". The neighbourhood path deletes nothing: an
    edge from inside the neighbourhood to outside it was derived from a fact that has not
    changed, so dropping and re-proposing it would only risk losing it, since the
    neighbourhood's facts are all the generator can see.
    """
    generator = EdgeGenerator(store)
    if fact_ids is None:
        with store.db.transaction() as connection:
            marks = _placeholders(len(REGENERABLE_TYPES))
            connection.execute(f"DELETE FROM edges WHERE etype IN ({marks})", REGENERABLE_TYPES)
        return generator.generate().written

    if not fact_ids:
        return 0
    facts = [fact for fact in (store.get(fact_id) for fact_id in fact_ids) if fact is not None]
    return generator.generate(facts).written


# --------------------------------------------------------------------- helpers


def _placeholders(count: int) -> str:
    return ",".join("?" for _ in range(count))
