"""L6 governance: the operations a human performs on the memory itself.

Three of the six layers were built and this one was not, which left a specific hole: the
three-axis state machine can express ``restricted`` and ``tombstoned``, and only one code
path could reach either of them (source-deletion triage). A state the system can represent
but never enter is a state that cannot be governed.

§11 names **four** forgetting mechanisms — TTL, state expiry, sensitive deletion, project
closure — and two of them were implemented. The four are here now, and they are four because
they answer four different questions:

``forget``
    Sensitive deletion. Erase one fact's content while keeping its existence. Not a delete: a
    row that vanishes makes a deleted memory indistinguishable from a memory that never
    existed, which is the failure the tombstone axis exists to prevent.
``restrict``
    Withhold content, keep existence and metadata — optionally until a deadline (``expires``).
    The difference from ``forget`` is what a reader sees: a restriction says "there is
    something here, you may not read it", a tombstone says "there was something here, it is
    gone". A restriction with a deadline is §11's TTL for the case where the content is fine
    but the *window* is not (a contract under negotiation, a draft plan).
``expire_due``
    §11's TTL, applied. A time-boxed restriction is a promise that it lifts by itself, and a
    promise that only keeps itself when somebody runs a command is not a mechanism — so this
    is what a scheduler, a CLI call or ``answer``'s maintenance hook runs.
``close_project``
    Project closure: everything in one project leaves default retrieval in one change set.
    Restricted rather than tombstoned, because closing a project is an *access* decision and
    not a content decision — the facts are still true and still auditable, and a member of
    the project (or an operator reversing the closure) must be able to read them again.

``audit_trail``
    Everything the log knows about one fact: its state, its evidence, the rebuilds that
    touched it, and the decisions recorded against it.

**Every operation writes a log entry, and none of them deletes a row.** §9 is explicit that a
failed repair must not delete its edges; the same reasoning applies to a *successful*
governance action, because the operator will be asked next month why a fact disappeared and
"the log would have told you" only works if the log was written.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import StrEnum

from ams.edges import mark_stale
from ams.errors import ProvenanceError
from ams.lifecycle import restrict as restrict_state
from ams.lifecycle import tombstone, unrestrict
from ams.models.fact import Fact, Visibility
from ams.store import FactStore, now_iso


class GovernanceAction(StrEnum):
    FORGET = "forget"
    RESTRICT = "restrict"
    RESURFACE = "resurface"
    EXPIRE = "expire"
    CLOSE_PROJECT = "close_project"


@dataclass(frozen=True, slots=True)
class GovernanceReport:
    """What happened to one fact, and what happened to the graph around it."""

    fact_id: str
    action: GovernanceAction
    before: Visibility
    after: Visibility
    edges_staled: int = 0
    log_id: str = ""
    already: bool = False
    expires: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "fact_id": self.fact_id,
            "action": str(self.action),
            "before": str(self.before),
            "after": str(self.after),
            "edges_staled": self.edges_staled,
            "log_id": self.log_id,
            "already": self.already,
            "expires": self.expires,
        }


def forget(store: FactStore, fact_id: str, *, reason: str = "", actor: str = "operator") -> GovernanceReport:
    """Erase a fact's content, keeping its existence and its evidence rows.

    Evidence rows are kept on purpose. ``ams.evidence.resolve`` already refuses to show a
    tombstoned fact's text, so the citation stays checkable by an auditor while the content
    stays unquotable by a reader — the one combination that makes a deletion verifiable.
    """
    return _apply(store, fact_id, GovernanceAction.FORGET, reason=reason, actor=actor)


def restrict(
    store: FactStore,
    fact_id: str,
    *,
    reason: str = "",
    actor: str = "operator",
    expires: str | None = None,
) -> GovernanceReport:
    """Withhold a fact's content without claiming it is gone.

    ``expires`` is an ISO date (``YYYY-MM-DD``) after which ``expire_due`` lifts the
    restriction. Storing a deadline rather than a duration is deliberate: a duration is
    relative to whenever the row happens to be read, which makes the same input produce
    different behaviour across two runs of the same script.
    """
    return _apply(store, fact_id, GovernanceAction.RESTRICT, reason=reason, actor=actor, expires=expires)


def _apply(
    store: FactStore,
    fact_id: str,
    action: GovernanceAction,
    *,
    reason: str,
    actor: str,
    expires: str | None = None,
) -> GovernanceReport:
    fact = store.get(fact_id)
    if fact is None:
        raise ProvenanceError(f"cannot {action} unknown fact {fact_id}")

    target = Visibility.TOMBSTONED if action is GovernanceAction.FORGET else Visibility.RESTRICTED
    if fact.visibility is target:
        # Idempotent: a governance action repeated is the same action, and an operator
        # re-running a script must not produce two audit entries for one decision.
        return GovernanceReport(
            fact_id=fact_id,
            action=action,
            before=fact.visibility,
            after=fact.visibility,
            already=True,
        )

    # Snapshotted *before* the transition. ``Fact`` is mutable and the lifecycle helpers
    # mutate in place, so reading ``fact.visibility`` after the call reports the new state as
    # the old one — which made every report claim "restricted -> restricted" and hid exactly
    # the change it was supposed to document.
    before = fact.visibility
    moved = tombstone(fact) if action is GovernanceAction.FORGET else restrict_state(fact)

    with store.db.transaction() as connection:
        connection.execute(
            "UPDATE facts SET visibility = ?, visibility_reason = ? WHERE id = ?",
            (str(moved.visibility), _reason_text(action, reason, actor, expires), fact_id),
        )
        log_id = _log(
            connection,
            fact_id,
            action,
            reason=reason,
            actor=actor,
            before=before,
            deadline=expires,
        )

    # §9: an edge touching a fact the reader may not use is a ``stale`` note, never a
    # deletion. The graph has to stay explainable after a removal, or the next reader
    # concludes the relationship never existed.
    staled = mark_stale(store)
    return GovernanceReport(
        fact_id=fact_id,
        action=action,
        before=before,
        after=moved.visibility,
        edges_staled=staled,
        log_id=log_id,
        expires=expires,
    )


def resurface(
    store: FactStore, fact_id: str, *, reason: str = "", actor: str = "operator"
) -> GovernanceReport:
    """Lift a *restriction*, and only a restriction.

    A tombstone is terminal by construction of the state machine, so "resurrect" is not an
    operation this module can offer even by mistake. That asymmetry is the point: a
    restriction was a decision about access, and access decisions are reversible; a
    tombstone was a decision about content, and un-deleting content has to be a new fact
    with new provenance rather than a state flip.
    """
    fact = store.get(fact_id)
    if fact is None:
        raise ProvenanceError(f"cannot resurface unknown fact {fact_id}")
    if fact.visibility is Visibility.NORMAL:
        return GovernanceReport(
            fact_id=fact_id,
            action=GovernanceAction.RESURFACE,
            before=fact.visibility,
            after=fact.visibility,
            already=True,
        )
    if fact.visibility is Visibility.TOMBSTONED:
        raise ProvenanceError(
            f"fact {fact_id} is tombstoned; a tombstone is terminal and a resurrection is a"
            " new fact, not a state change"
        )
    before = fact.visibility
    lifted = unrestrict(fact)
    with store.db.transaction() as connection:
        connection.execute(
            "UPDATE facts SET visibility = ?, visibility_reason = '' WHERE id = ?",
            (str(lifted.visibility), fact_id),
        )
        log_id = _log(
            connection, fact_id, GovernanceAction.RESURFACE, reason=reason, actor=actor,
            before=before,
        )
    _rewaken_edges(store, [fact_id])
    return GovernanceReport(
        fact_id=fact_id,
        action=GovernanceAction.RESURFACE,
        before=before,
        after=lifted.visibility,
        log_id=log_id,
    )


def expire_due(store: FactStore, *, now: str | None = None, actor: str = "clock") -> list[GovernanceReport]:
    """§11's TTL: lift every restriction whose deadline has passed.

    Idempotent, and it only ever touches ``restricted`` rows — a tombstone has no deadline
    to reach. Called by whatever schedules maintenance; the function itself is not a
    scheduler, because §12's P4 decision was explicitly *not* to build one.
    """
    today = (now or now_iso())[:10]
    rows = store.db.connection.execute(
        "SELECT id FROM facts WHERE visibility = 'restricted' AND visibility_reason LIKE '%until=%'"
        " ORDER BY id"
    ).fetchall()
    due: list[GovernanceReport] = []
    for row in rows:
        deadline = _deadline_of(row["id"], store)
        if deadline is None or deadline > today:
            continue
        due.append(
            resurface(store, row["id"], reason=f"ttl expired {deadline}", actor=actor)
        )
        _retag(store, row["id"], GovernanceAction.EXPIRE, deadline)
    return due


def close_project(
    store: FactStore, project_id: str, *, reason: str = "", actor: str = "operator"
) -> dict[str, object]:
    """§11's project closure: everything in the project leaves default retrieval at once.

    One change set rather than a loop of independent updates: a half-closed project is the
    worst of both worlds — some facts still answer, so the reader trusts the answers, and
    some do not, so the answers are wrong in a way nothing signals.

    Reversal is ``reopen_project``, which lifts exactly the restrictions this call made and
    leaves alone anything restricted for another reason. That distinction lives in
    ``visibility_reason``, and it is why the reason string is written by the operation
    instead of by the caller.
    """
    marker = f"project_closed:{project_id}"
    ids = [
        row["id"]
        for row in store.db.connection.execute(
            "SELECT id FROM facts WHERE project_id = ? AND visibility = 'normal' ORDER BY id",
            (project_id,),
        ).fetchall()
    ]
    log_id = ""
    with store.db.transaction() as connection:
        connection.execute(
            "UPDATE facts SET visibility = 'restricted', visibility_reason = ?"
            " WHERE project_id = ? AND visibility = 'normal'",
            (f"{marker} by {actor}: {reason or 'no reason given'}", project_id),
        )
        log_id = f"rb_{uuid.uuid4().hex[:16]}"
        connection.execute(
            "INSERT INTO rebuild_log (id, trigger, scope, level, reason, started_at,"
            " finished_at, result) VALUES (?,?,?,?,?,?,?,?)",
            (
                log_id,
                "operator_confirm",
                f"project:{project_id}",
                1,
                f"close_project by {actor}: {reason or 'no reason given'} ({len(ids)} facts)",
                now_iso(),
                now_iso(),
                "ok",
            ),
        )
    staled = mark_stale(store)
    return {
        "project_id": project_id,
        "restricted": len(ids),
        "edges_staled": staled,
        "log_id": log_id,
        "action": str(GovernanceAction.CLOSE_PROJECT),
    }


def reopen_project(
    store: FactStore, project_id: str, *, reason: str = "", actor: str = "operator"
) -> dict[str, object]:
    """Undo ``close_project``: lift only the restrictions the closure itself placed."""
    marker = f"project_closed:{project_id}"
    rows = store.db.connection.execute(
        "SELECT id FROM facts WHERE project_id = ? AND visibility = 'restricted'"
        " AND visibility_reason LIKE ? ORDER BY id",
        (project_id, f"{marker}%"),
    ).fetchall()
    reopened = 0
    for row in rows:
        try:
            resurface(store, row["id"], reason=reason or "project reopened", actor=actor)
            reopened += 1
        except ProvenanceError:  # pragma: no cover - the filter above guarantees restricted
            continue
    return {"project_id": project_id, "reopened": reopened, "action": "reopen_project"}


def _reason_text(
    action: GovernanceAction, reason: str, actor: str, expires: str | None
) -> str:
    """The machine-readable half of ``visibility_reason``.

    Starts with the action name so that a later operation can recognise its own work
    (``reopen_project`` filters on the prefix) and so that a human reading the table sees the
    operation before the prose.
    """
    text = f"{action} by {actor}: {reason or 'no reason given'}"
    if expires:
        text += f" until={expires}"
    return text


def _deadline_of(fact_id: str, store: FactStore) -> str | None:
    row = store.db.connection.execute(
        "SELECT visibility_reason FROM facts WHERE id = ?", (fact_id,)
    ).fetchone()
    if row is None or not row["visibility_reason"]:
        return None
    text = str(row["visibility_reason"])
    marker = "until="
    position = text.find(marker)
    if position < 0:
        return None
    return text[position + len(marker) : position + len(marker) + 10]


def _retag(
    store: FactStore, fact_id: str, action: GovernanceAction, deadline: str
) -> None:
    """Relabel one fact's reason after a TTL lift, so the log reads as the history it is."""
    row = store.db.connection.execute(
        "SELECT visibility_reason FROM facts WHERE id = ?", (fact_id,)
    ).fetchone()
    prefix = str(row["visibility_reason"]) if row and row["visibility_reason"] else ""
    with store.db.transaction() as connection:
        connection.execute(
            "UPDATE facts SET visibility_reason = ? WHERE id = ?",
            (f"{action} at {deadline}; was: {prefix}", fact_id),
        )


def _rewaken_edges(store: FactStore, fact_ids: list[str]) -> int:
    """Bring back edges that went stale only because of a now-lifted restriction.

    Without this, resurfacing a fact leaves it correct and unreachable: every edge touching
    it is ``stale``, so expansion never finds it and the next consistency pass counts it as
    an orphan. The inverse rule of ``mark_stale`` belongs in the same module as the forward
    one, or the two drift.
    """
    if not fact_ids:
        return 0
    marks = ",".join("?" for _ in fact_ids)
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
            (*fact_ids, *fact_ids),
        )
        return cursor.rowcount or 0


def _log(
    connection,
    fact_id: str,
    action: GovernanceAction,
    *,
    reason: str,
    actor: str,
    before: Visibility,
    deadline: str | None = None,
) -> str:
    """One ``rebuild_log`` row per governance decision.

    Reuses the rebuild log rather than inventing a second audit table: the table already
    answers "who changed the derived layer and why", which is the same question a
    governance action raises. ``trigger`` has no ``governance`` value and SQLite cannot
    alter a CHECK in place, so ``operator_confirm`` carries it — with the reason naming the
    action, so the log still reads correctly.
    """
    log_id = f"rb_{uuid.uuid4().hex[:16]}"
    text = f"{action} by {actor}: {reason or 'no reason given'} (visibility {before} -> next)"
    if deadline:
        text += f" until {deadline}"
    connection.execute(
        "INSERT INTO rebuild_log (id, trigger, scope, level, reason, started_at,"
        " finished_at, result) VALUES (?,?,?,?,?,?,?,?)",
        (log_id, "operator_confirm", fact_id, 1, text, now_iso(), now_iso(), "ok"),
    )
    return log_id


def audit_trail(store: FactStore, fact_id: str) -> dict[str, object]:
    """Everything on record about one fact.

    The point is that a reader can answer "why am I not seeing this?" without database
    access: state axes, evidence, the rebuilds that touched it, and the decisions.
    """
    fact = store.get(fact_id)
    if fact is None:
        raise ProvenanceError(f"unknown fact {fact_id}")
    sources = store.sources(fact_id)
    logs = store.db.connection.execute(
        "SELECT id, trigger, level, reason, started_at, finished_at, result FROM rebuild_log"
        " WHERE scope = ? OR scope LIKE ? ORDER BY started_at DESC",
        (fact_id, f"%{fact_id}%"),
    ).fetchall()
    edges = store.db.connection.execute(
        "SELECT etype, state, CASE WHEN src_fact = ? THEN dst_fact ELSE src_fact END AS other"
        " FROM edges WHERE src_fact = ? OR dst_fact = ? ORDER BY etype, state",
        (fact_id, fact_id, fact_id),
    ).fetchall()
    return {
        "fact_id": fact_id,
        "state": {
            "lifecycle": str(fact.lifecycle),
            "validity": str(fact.validity),
            "visibility": str(fact.visibility),
        },
        "attributed_to": str(fact.attributed_to),
        "statement": (
            "" if fact.visibility is not Visibility.NORMAL else fact.statement
        ),
        "sources": [
            {
                "block_id": source.block_id,
                "file_path": source.file_path,
                "char_start": source.char_start,
                "char_end": source.char_end,
            }
            for source in sources
        ],
        "edges": [dict(row) for row in edges],
        "log": [dict(row) for row in logs],
    }
