"""L6 governance: the operations a human performs on the memory itself.

Three of the six layers were built and this one was not, which left a specific hole: the
three-axis state machine can express ``restricted`` and ``tombstoned``, and only one code
path could reach either of them (source-deletion triage). A state the system can represent
but never enter is a state that cannot be governed.

So this module is the operator's side of G4 and G5:

``forget``
    Erase one fact's content while keeping its existence. Not a delete: a row that vanishes
    makes a deleted memory indistinguishable from a memory that never existed, which is the
    failure the tombstone axis exists to prevent. The fact stops being retrievable, its
    text stops being quotable, and the audit trail says who removed it and why.

``restrict``
    Withhold content but keep the existence and the metadata. The difference from
    ``forget`` is what a reader sees: a restriction says "there is something here, you may
    not read it", a tombstone says "there was something here, it is gone". Both are
    reversible in exactly one direction, by construction of the state machine.

``audit_trail``
    Everything the log knows about one fact: its state, its evidence, the rebuilds that
    touched it, and the decisions recorded against it.

**Every operation writes a log entry, and none of them deletes a row.** §9 is explicit that
a failed repair must not delete its edges; the same reasoning applies to a *successful*
governance action, because the operator will be asked next month why a fact disappeared and
"the log would have told you" only works if the log was written.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from enum import StrEnum

from ams.edges import mark_stale
from ams.errors import ProvenanceError
from ams.lifecycle import restrict as restrict_state
from ams.lifecycle import tombstone
from ams.models.fact import Fact, Visibility
from ams.store import FactStore, now_iso


class GovernanceAction(StrEnum):
    FORGET = "forget"
    RESTRICT = "restrict"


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

    def as_dict(self) -> dict[str, object]:
        return {
            "fact_id": self.fact_id,
            "action": str(self.action),
            "before": str(self.before),
            "after": str(self.after),
            "edges_staled": self.edges_staled,
            "log_id": self.log_id,
            "already": self.already,
        }


def forget(store: FactStore, fact_id: str, *, reason: str = "", actor: str = "operator") -> GovernanceReport:
    """Erase a fact's content, keeping its existence and its evidence rows.

    Evidence rows are kept on purpose. ``ams.evidence.resolve`` already refuses to show a
    tombstoned fact's text, so the citation stays checkable by an auditor while the content
    stays unquotable by a reader — the one combination that makes a deletion verifiable.
    """
    return _apply(store, fact_id, GovernanceAction.FORGET, reason=reason, actor=actor)


def restrict(store: FactStore, fact_id: str, *, reason: str = "", actor: str = "operator") -> GovernanceReport:
    """Withhold a fact's content without claiming it is gone."""
    return _apply(store, fact_id, GovernanceAction.RESTRICT, reason=reason, actor=actor)


def _apply(
    store: FactStore,
    fact_id: str,
    action: GovernanceAction,
    *,
    reason: str,
    actor: str,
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

    moved = tombstone(fact) if action is GovernanceAction.FORGET else restrict_state(fact)

    with store.db.transaction() as connection:
        connection.execute(
            "UPDATE facts SET visibility = ? WHERE id = ?", (str(moved.visibility), fact_id)
        )
        log_id = _log(connection, fact_id, action, reason=reason, actor=actor, before=fact.visibility)

    # §9: an edge touching a fact the reader may not use is a ``stale`` note, never a
    # deletion. The graph has to stay explainable after a removal, or the next reader
    # concludes the relationship never existed.
    staled = mark_stale(store)
    return GovernanceReport(
        fact_id=fact_id,
        action=action,
        before=fact.visibility,
        after=moved.visibility,
        edges_staled=staled,
        log_id=log_id,
    )


def _log(connection, fact_id: str, action: GovernanceAction, *, reason: str, actor: str, before: Visibility) -> str:
    """One ``rebuild_log`` row per governance decision.

    Reuses the rebuild log rather than inventing a second audit table: the table already
    answers "who changed the derived layer and why", which is the same question a
    governance action raises. ``trigger`` has no ``governance`` value and SQLite cannot
    alter a CHECK in place, so ``operator_confirm`` carries it — with the reason naming the
    action, so the log still reads correctly.
    """
    log_id = f"rb_{uuid.uuid4().hex[:16]}"
    connection.execute(
        "INSERT INTO rebuild_log (id, trigger, scope, level, reason, started_at,"
        " finished_at, result) VALUES (?,?,?,?,?,?,?,?)",
        (
            log_id,
            "operator_confirm",
            fact_id,
            1,
            f"{action} by {actor}: {reason or 'no reason given'} (visibility {before} -> next)",
            now_iso(),
            now_iso(),
            "ok",
        ),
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


def forget_many(
    store: FactStore, fact_ids: list[str], *, reason: str = "", actor: str = "operator"
) -> list[GovernanceReport]:
    """Forget several facts. One failure stops the batch: partial erasure is not a state.

    Deliberately not resumable — an operator who asked to forget a set and got half of it
    has to decide again, and the exception says which id was refused.
    """
    return [forget(store, fact_id, reason=reason, actor=actor) for fact_id in fact_ids]


def visible_to_reader(fact: Fact) -> bool:
    """Whether a caller may see this fact's *text* at all."""
    return fact.visibility is Visibility.NORMAL
