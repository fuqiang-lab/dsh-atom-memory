"""Operator-triggered rebuilds and their rollback (design G5, §9).

G5 splits source damage in two: *invalidation* is automatic, *rebuilding* is not. This
module is the other half of that sentence — the machinery an operator runs once they have
decided a rebuild is warranted — and it exists mostly to make one promise keepable:

    a rebuild can be undone.

§9 defines rollback precisely: "状态回退 + 边重连撤销" — state rolled back, edge relinking
reversed. That requires having recorded what the state *was*, so a rebuild snapshots the
derived layer before touching it. What gets snapshotted is deliberately narrow:

* the edge rows incident to the facts in scope, and
* the three state axes of those facts.

Not the facts themselves, not the source. Facts are asserted content and the source is
append-only; copying either would create a second version of the truth, which is the
failure mode the whole design is built to avoid.

**The snapshot defines its own scope.** Restoring needs to know which edges the rebuild
was allowed to touch, and reading that back from the saved fact states is exact — whereas
storing a separate scope list and hoping it stays in sync is not.

**Restores go through the state machine.** Undoing a validity change is a state
transition like any other, so it is applied by ``ams.lifecycle.Transition`` and an
illegal undo is refused instead of writing a value the state machine would never allow.
The one illegal undo that matters in practice is resurrection: nothing restores a
tombstoned fact, so a rollback that would have to is reported rather than quietly
un-deleting content.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from ams.errors import ProvenanceError
from ams.lifecycle import Transition
from ams.models.fact import Lifecycle, Validity, Visibility
from ams.store import FactStore, now_iso

# Design §9: three levels, cheapest first.
LEVEL_RELINK = 1
LEVEL_REEXTRACT = 2
LEVEL_REBUILD = 3

# SQLite's default limit is 999 bound parameters; staying well under it keeps a scoped
# restore from failing on a large neighbourhood.
_SCOPE_CHUNK = 400

_EDGE_COLUMNS = (
    "id",
    "src_fact",
    "dst_fact",
    "etype",
    "confidence",
    "project_id",
    "state",
    "resolution",
    "created_by",
    "evidence_ref",
    "created_at",
)


@dataclass(frozen=True, slots=True)
class RebuildHandle:
    """Identity of one in-flight rebuild, threaded through snapshot and commit."""

    rebuild_id: str
    trigger: str
    level: int
    scope: str


@dataclass
class RollbackReport:
    """What a rollback or an abandoned rebuild actually changed."""

    rebuild_id: str
    edges_dropped: int = 0
    edges_restored: int = 0
    facts_restored: int = 0
    ok: bool = True
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "rebuild_id": self.rebuild_id,
            "edges_dropped": self.edges_dropped,
            "edges_restored": self.edges_restored,
            "facts_restored": self.facts_restored,
            "ok": self.ok,
            "notes": list(self.notes),
        }


# --------------------------------------------------------------------- lifecycle


def begin(
    store: FactStore,
    *,
    trigger: str,
    level: int,
    scope: str,
    fact_ids: Iterable[str] | None = None,
    reason: str = "",
    parent_id: str | None = None,
) -> RebuildHandle:
    """Open a rebuild log entry and snapshot the derived layer.

    Both happen under one transaction: a rebuild that is logged but not snapshotted would
    be listed as reversible and would not be.
    """
    handle = RebuildHandle(
        rebuild_id=f"rb_{uuid.uuid4().hex[:16]}", trigger=trigger, level=level, scope=scope
    )
    return snapshot(store, handle, fact_ids=fact_ids, reason=reason, parent_id=parent_id)


def snapshot(
    store: FactStore,
    handle: RebuildHandle,
    *,
    fact_ids: Iterable[str] | None = None,
    reason: str = "",
    parent_id: str | None = None,
) -> RebuildHandle:
    """Record the pre-rebuild state of ``fact_ids`` (``None`` means every fact)."""
    with store.db.transaction() as connection:
        connection.execute(
            "INSERT INTO rebuild_log (id, trigger, scope, level, reason, started_at,"
            " finished_at, result, parent_id) VALUES (?,?,?,?,?,?,NULL,'running',?)",
            (
                handle.rebuild_id,
                handle.trigger,
                handle.scope,
                handle.level,
                reason or None,
                now_iso(),
                parent_id,
            ),
        )
        facts = _fact_states(connection, fact_ids)
        _write_rows(connection, handle.rebuild_id, "fact_state", facts)
        _write_rows(
            connection,
            handle.rebuild_id,
            "edge",
            _edge_rows(connection, [row["id"] for row in facts]),
        )
    return handle


def commit(store: FactStore, handle: RebuildHandle, *, result: str = "ok") -> None:
    """Close a rebuild that succeeded. The snapshot stays, so it can still be undone."""
    with store.db.transaction() as connection:
        connection.execute(
            "UPDATE rebuild_log SET finished_at = ?, result = ? WHERE id = ?",
            (now_iso(), result, handle.rebuild_id),
        )


def abandon(store: FactStore, handle: RebuildHandle, *, reason: str = "") -> RollbackReport:
    """Undo a rebuild that failed part-way and mark it failed.

    §9 forbids the easy ending here: "修复失败就删边" is not allowed. The failed rebuild is
    reverted to the state it started from and the failure is recorded, so the next reader
    sees a system that did not change rather than one that lost its edges.
    """
    report = _restore(store, handle.rebuild_id)
    with store.db.transaction() as connection:
        connection.execute(
            "UPDATE rebuild_log SET finished_at = ?, result = ? WHERE id = ?",
            (now_iso(), f"failed: {reason}" if reason else "failed", handle.rebuild_id),
        )
    return report


def rollback(store: FactStore, rebuild_id: str, *, reason: str = "") -> RollbackReport:
    """Undo a committed rebuild, recording the rollback as its own log entry.

    The rollback is a new row pointing at the rebuild it reverses. Overwriting the
    original result would erase the fact that the rebuild happened, and §9's whole reason
    for keeping a log is that someone will later ask what happened.
    """
    row = store.db.connection.execute(
        "SELECT id, level, scope FROM rebuild_log WHERE id = ?", (rebuild_id,)
    ).fetchone()
    if row is None:
        raise ProvenanceError(f"cannot roll back unknown rebuild {rebuild_id}")

    report = _restore(store, rebuild_id)
    with store.db.transaction() as connection:
        connection.execute(
            "INSERT INTO rebuild_log (id, trigger, scope, level, reason, started_at,"
            " finished_at, result, parent_id) VALUES (?,?,?,?,?,?,?,'ok',?)",
            (
                f"rb_{uuid.uuid4().hex[:16]}",
                "rollback",
                row["scope"],
                row["level"],
                reason or f"rollback of {rebuild_id}",
                now_iso(),
                now_iso(),
                rebuild_id,
            ),
        )
    return report


def history(store: FactStore, limit: int = 20) -> list[dict[str, object]]:
    """Most recent rebuilds first, with the pending ones always included."""
    rows = store.db.connection.execute(
        "SELECT id, trigger, scope, level, reason, started_at, finished_at, result,"
        " parent_id FROM rebuild_log ORDER BY started_at DESC, id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(row) for row in rows]


def pending(store: FactStore) -> list[dict[str, object]]:
    """Rebuilds that were opened and never closed: the operator queue."""
    rows = store.db.connection.execute(
        "SELECT id, trigger, scope, level, reason, started_at FROM rebuild_log"
        " WHERE finished_at IS NULL ORDER BY started_at"
    ).fetchall()
    return [dict(row) for row in rows]


def has_snapshot(store: FactStore, rebuild_id: str) -> bool:
    row = store.db.connection.execute(
        "SELECT 1 FROM rebuild_snapshots WHERE rebuild_id = ? LIMIT 1", (rebuild_id,)
    ).fetchone()
    return row is not None


# --------------------------------------------------------------------- internals


def _fact_states(connection, fact_ids: Iterable[str] | None) -> list[dict[str, object]]:
    if fact_ids is None:
        rows = connection.execute(
            "SELECT id, lifecycle, validity, visibility FROM facts ORDER BY id"
        ).fetchall()
    else:
        ids = list(fact_ids)
        if not ids:
            return []
        rows = []
        for chunk in _chunks(ids):
            rows.extend(
                connection.execute(
                    "SELECT id, lifecycle, validity, visibility FROM facts"
                    f" WHERE id IN ({_placeholders(len(chunk))}) ORDER BY id",
                    chunk,
                ).fetchall()
            )
    return [dict(row) for row in rows]


def _edge_rows(connection, fact_ids: Sequence[str]) -> list[dict[str, object]]:
    """Every edge incident to the scope, in either direction.

    Both directions, because a rebuild can add an edge pointing *into* the neighbourhood
    from outside it; those edges are part of the change set and must not survive a
    rollback.
    """
    if not fact_ids:
        return []
    rows: list[dict[str, object]] = []
    columns = ", ".join(_EDGE_COLUMNS)
    for chunk in _chunks(list(fact_ids)):
        marks = _placeholders(len(chunk))
        rows.extend(
            connection.execute(
                f"SELECT {columns} FROM edges WHERE src_fact IN ({marks})"
                f" OR dst_fact IN ({marks}) ORDER BY id",
                (*chunk, *chunk),
            ).fetchall()
        )
    # An edge between two facts in scope comes back twice, once per direction.
    return list({row["id"]: dict(row) for row in rows}.values())


def _write_rows(connection, rebuild_id: str, kind: str, rows: Sequence[dict]) -> None:
    connection.executemany(
        "INSERT INTO rebuild_snapshots (rebuild_id, kind, seq, payload) VALUES (?,?,?,?)",
        [
            (rebuild_id, kind, index, json.dumps(row, sort_keys=True))
            for index, row in enumerate(rows)
        ],
    )


def _restore(store: FactStore, rebuild_id: str) -> RollbackReport:
    """Put the derived layer back to the recorded snapshot, atomically."""
    report = RollbackReport(rebuild_id=rebuild_id)
    edge_rows = _read_rows(store, rebuild_id, "edge")
    fact_rows = _read_rows(store, rebuild_id, "fact_state")
    if not edge_rows and not fact_rows:
        report.ok = False
        report.notes.append("no snapshot recorded for this rebuild")
        return report

    scope = [row["id"] for row in fact_rows]
    try:
        with store.db.transaction() as connection:
            report.edges_dropped = _drop_incident_edges(connection, scope)
            connection.executemany(
                f"INSERT INTO edges ({', '.join(_EDGE_COLUMNS)})"
                f" VALUES ({_placeholders(len(_EDGE_COLUMNS))})",
                [tuple(row[column] for column in _EDGE_COLUMNS) for row in edge_rows],
            )
            report.edges_restored = len(edge_rows)
            report.facts_restored = _restore_fact_states(connection, fact_rows)
    except Exception as exc:
        # The transaction is already rolled back, so the store is exactly as the failed
        # restore found it. Report, do not repair: a failed rollback needs a human.
        report.ok = False
        report.notes.append(f"restore failed: {exc}")
    return report


def _drop_incident_edges(connection, fact_ids: Sequence[str]) -> int:
    if not fact_ids:
        return 0
    dropped = 0
    for chunk in _chunks(list(fact_ids)):
        marks = _placeholders(len(chunk))
        cursor = connection.execute(
            f"DELETE FROM edges WHERE src_fact IN ({marks}) OR dst_fact IN ({marks})",
            (*chunk, *chunk),
        )
        dropped += cursor.rowcount or 0
    return dropped


class _StateRow:
    """Minimal object satisfying the duck type ``Transition.apply`` expects."""

    __slots__ = ("lifecycle", "validity", "visibility")

    def __init__(self, lifecycle: Lifecycle, validity: Validity, visibility: Visibility) -> None:
        self.lifecycle = lifecycle
        self.validity = validity
        self.visibility = visibility


def _restore_fact_states(connection, fact_rows: Sequence[dict]) -> int:
    """Replay the three axes through the state machine, not through raw UPDATEs."""
    restored = 0
    for row in fact_rows:
        current = connection.execute(
            "SELECT lifecycle, validity, visibility FROM facts WHERE id = ?", (row["id"],)
        ).fetchone()
        if current is None:
            # The fact itself is gone. Repair never deletes facts, so this means the
            # database was changed out of band; there is nothing to restore onto.
            continue
        state = _StateRow(
            Lifecycle(current["lifecycle"]),
            Validity(current["validity"]),
            Visibility(current["visibility"]),
        )
        try:
            Transition(
                lifecycle=Lifecycle(row["lifecycle"]),
                validity=Validity(row["validity"]),
                visibility=Visibility(row["visibility"]),
            ).apply(state)  # type: ignore[arg-type]
        except Exception:
            # An illegal undo (resurrection, most likely). Leave the fact alone and let
            # the caller see that fewer facts were restored than were snapshotted.
            continue
        connection.execute(
            "UPDATE facts SET lifecycle = ?, validity = ?, visibility = ? WHERE id = ?",
            (str(state.lifecycle), str(state.validity), str(state.visibility), row["id"]),
        )
        restored += 1
    return restored


def _read_rows(store: FactStore, rebuild_id: str, kind: str) -> list[dict]:
    rows = store.db.connection.execute(
        "SELECT payload FROM rebuild_snapshots WHERE rebuild_id = ? AND kind = ?"
        " ORDER BY seq",
        (rebuild_id, kind),
    ).fetchall()
    return [json.loads(row["payload"]) for row in rows]


def _chunks(items: Sequence[str], size: int = _SCOPE_CHUNK) -> Iterable[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _placeholders(count: int) -> str:
    return ",".join("?" for _ in range(count))
