"""Governance: forget, restrict, and the audit trail.

Both operations reach a state the three-axis machine could already express and no code path
could enter. The tests are about the two properties that make government different from a
delete: the content stops being readable, and the existence does not stop existing.
"""

from __future__ import annotations

import pytest

from ams.edges import EdgeGenerator
from ams.errors import ProvenanceError
from ams.evidence import EvidenceState, resolve
from ams.governance import (
    GovernanceAction,
    audit_trail,
    forget,
    forget_many,
    restrict,
    visible_to_reader,
)
from ams.index import Indexer
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.retrieve import Retriever
from ams.storage.db import Database
from ams.store import FactStore, build_fact


@pytest.fixture()
def store() -> FactStore:
    database = Database.in_memory()
    database.migrate()
    return FactStore(database)


def _add(
    store: FactStore,
    statement: str,
    *,
    subject: str = "插件",
    object_: str = "周四",
    day: str = "2026-12-08",
) -> str:
    block = f"b{abs(hash(statement)) % 10**8}"
    fact = build_fact(
        statement=statement,
        sources=(
            FactSource(
                file_path="sessions/s1.md",
                block_id=block,
                block_hash="h",
                char_start=0,
                char_end=max(1, len(statement)),
            ),
        ),
        project_id="p1",
        fact_type=FactType.PLAN,
        attributed_to=AttributedTo.USER,
        subject=subject,
        predicate="上线",
        object_=object_,
        valid_from=day,
    )
    return store.add(fact).fact.fact_id


# ------------------------------------------------------------------- forgetting


def test_forget_keeps_the_fact_and_hides_its_text(store: FactStore) -> None:
    fact_id = _add(store, "插件周四上线")

    report = forget(store, fact_id, reason="user asked")

    assert report.action is GovernanceAction.FORGET
    assert str(report.after) == "tombstoned"
    assert store.get(fact_id) is not None, "a tombstone is not a delete"
    assert store.sources(fact_id), "the evidence row stays, so an auditor can check it"
    assert resolve(store, fact_id).state is EvidenceState.DELETED


def test_forget_is_idempotent(store: FactStore) -> None:
    """An operator re-running a script must not produce two audit entries."""
    fact_id = _add(store, "插件周四上线")
    first = forget(store, fact_id, reason="once")
    second = forget(store, fact_id, reason="once")

    assert first.already is False
    assert second.already is True
    rows = store.db.connection.execute(
        "SELECT COUNT(*) FROM rebuild_log WHERE scope = ?", (fact_id,)
    ).fetchone()[0]
    assert rows == 1


def test_forget_writes_an_audit_entry(store: FactStore) -> None:
    fact_id = _add(store, "插件周四上线")
    report = forget(store, fact_id, reason="user asked", actor="alice")

    assert report.log_id
    row = store.db.connection.execute(
        "SELECT reason, result FROM rebuild_log WHERE id = ?", (report.log_id,)
    ).fetchone()
    assert "forget" in row["reason"]
    assert "alice" in row["reason"]
    assert "user asked" in row["reason"]
    assert row["result"] == "ok"


def test_forget_stales_the_edges_instead_of_deleting_them(store: FactStore) -> None:
    """§9: the graph stays explainable after a removal."""
    anchor = _add(store, "插件周四上线", subject="插件", object_="周四")
    _add(store, "插件评审完成", subject="插件", object_="评审", day="2026-12-09")
    EdgeGenerator(store).generate()
    before = store.db.connection.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
    assert before > 0

    report = forget(store, anchor, reason="erasure request")

    after = store.db.connection.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
    assert after == before, "no edge may be deleted by a governance action"
    assert report.edges_staled >= 0
    states = {
        row["state"]
        for row in store.db.connection.execute(
            "SELECT state FROM edges WHERE src_fact = ? OR dst_fact = ?", (anchor, anchor)
        ).fetchall()
    }
    assert states <= {"stale", "active"}


def test_forget_removes_it_from_search(store: FactStore) -> None:
    fact_id = _add(store, "插件周四上线")
    indexer = Indexer(store)
    indexer.repair()
    retriever = Retriever(store, indexer)
    assert fact_id in {hit.fact_id for hit in retriever.search("插件上线", "p1").hits}

    forget(store, fact_id, reason="erasure request")

    result = retriever.search("插件上线", "p1")
    assert fact_id not in {hit.fact_id for hit in result.hits}
    assert fact_id in result.tombstones, "the removal stays visible"


def test_forgetting_an_unknown_fact_is_refused(store: FactStore) -> None:
    with pytest.raises(ProvenanceError):
        forget(store, "f_missing", reason="typo")


def test_forget_many_stops_on_the_first_failure(store: FactStore) -> None:
    """Partial erasure is not a state; the exception names what was refused."""
    first = _add(store, "插件周四上线")
    forget_many(store, [first], reason="batch")
    assert str(store.get(first).visibility) == "tombstoned"
    with pytest.raises(ProvenanceError):
        forget_many(store, [_add(store, "插件周五上线"), "f_missing"], reason="batch")


# ------------------------------------------------------------------ restriction


def test_restrict_withholds_content_but_keeps_existence(store: FactStore) -> None:
    fact_id = _add(store, "插件周四上线")

    report = restrict(store, fact_id, reason="contains a customer name")

    assert str(report.after) == "restricted"
    evidence = resolve(store, fact_id)
    assert evidence.state is EvidenceState.RESTRICTED
    assert evidence.statement == "", "a restricted fact's text is not returned"
    assert "受限" in evidence.audit_note


def test_restricted_is_not_tombstoned(store: FactStore) -> None:
    """The two are different sentences to the reader: withheld vs gone."""
    restricted = restrict(store, _add(store, "插件周四上线"), reason="sensitive")
    forgotten = forget(store, _add(store, "插件周五上线", object_="周五"), reason="request")
    assert str(restricted.after) != str(forgotten.after)


def test_nothing_resurrects_a_tombstone(store: FactStore) -> None:
    """The state machine has no path back, and governance does not add one."""
    fact_id = _add(store, "插件周四上线")
    forget(store, fact_id, reason="request")
    with pytest.raises(Exception):
        restrict(store, fact_id, reason="second thought")


def test_visible_to_reader_matches_the_axis(store: FactStore) -> None:
    normal = _add(store, "插件周四上线")
    hidden = _add(store, "插件周五上线", object_="周五")
    restrict(store, hidden, reason="sensitive")

    assert visible_to_reader(store.get(normal)) is True
    assert visible_to_reader(store.get(hidden)) is False


# --------------------------------------------------------------- audit trail


def test_the_trail_answers_why_am_i_not_seeing_this(store: FactStore) -> None:
    fact_id = _add(store, "插件周四上线")
    forget(store, fact_id, reason="user asked", actor="alice")

    trail = audit_trail(store, fact_id)

    assert trail["fact_id"] == fact_id
    assert trail["state"]["visibility"] == "tombstoned"
    assert trail["statement"] == "", "a tombstoned statement is not repeated in the audit"
    assert trail["sources"], "the citation stays checkable"
    assert any("forget" in (entry["reason"] or "") for entry in trail["log"])


def test_the_trail_shows_edges_both_directions(store: FactStore) -> None:
    anchor = _add(store, "插件周四上线", object_="周四")
    other = _add(store, "插件评审完成", object_="评审", day="2026-12-09")
    EdgeGenerator(store).generate()

    trail = audit_trail(store, anchor)
    assert trail["edges"]
    assert any(edge["other"] == other for edge in trail["edges"])


def test_the_trail_of_a_normal_fact_quotes_its_statement(store: FactStore) -> None:
    fact_id = _add(store, "插件周四上线")
    trail = audit_trail(store, fact_id)
    assert trail["statement"] == "插件周四上线"
    assert trail["state"]["visibility"] == "normal"


def test_the_trail_of_an_unknown_fact_is_refused(store: FactStore) -> None:
    with pytest.raises(ProvenanceError):
        audit_trail(store, "f_missing")
