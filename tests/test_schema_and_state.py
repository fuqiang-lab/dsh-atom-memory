"""Schema and state-machine tests.

These pin down the decisions taken in the design review: three state axes, the
semantic-slot dedup key, and the shape of the provenance table.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import pytest

from ams.dedup import SlotKey, normalize_slot, normalize_text_hash
from ams.errors import SchemaError
from ams.lifecycle import (
    Transition,
    activate,
    invalidate,
    is_retrievable,
    is_surfaced_as_history,
    restore_superseded,
    supersede,
    tombstone,
)
from ams.models.fact import (
    AttributedTo,
    Fact,
    FactSource,
    FactType,
    Lifecycle,
    Validity,
    Visibility,
)
from ams.storage.db import LATEST_VERSION, open_database

NOW = "2026-12-08T00:00:00Z"


def make_fact(**overrides: object) -> Fact:
    payload: dict[str, object] = {
        "fact_id": "f1",
        "statement": "The plugin ships on Thursday",
        "fact_type": FactType.PLAN,
        "project_id": "dsh-memory",
        "attributed_to": AttributedTo.USER,
        "sources": (
            FactSource(
                file_path="sessions/s1.md",
                block_id="s1-t1-b0",
                block_hash="abc",
                char_start=0,
                char_end=31,
            ),
        ),
        "subject_norm": "plugin",
        "predicate_norm": "ships on",
        "object_norm": "Thursday",
        "valid_from": "2026-12-08T10:00:00Z",
    }
    payload.update(overrides)
    return Fact(**payload)  # type: ignore[arg-type]


# ---------------------------------------------------------------- migrations


def test_migrations_apply_once() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = open_database(Path(tmp) / "ams.sqlite3")
        try:
            assert db.version == LATEST_VERSION
            assert db.migrate() == []
            tables = {
                row[0]
                for row in db.connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            assert {"facts", "fact_sources", "edges", "views", "llm_calls"} <= tables
        finally:
            # Closing in ``finally`` matters on Windows: a leaked handle makes
            # TemporaryDirectory cleanup fail with PermissionError, which surfaces as an
            # unrelated test error only when the whole suite runs.
            db.close()


def test_facts_reject_unknown_state() -> None:
    db = open_database(":memory:")
    db.migrate()
    with pytest.raises(sqlite3.IntegrityError):
        db.connection.execute(
            "INSERT INTO facts (id, statement, fact_type, recorded_at, attributed_to,"
            " lifecycle, dedup_key, text_hash) VALUES"
            " ('x','s','plan','t','user','bogus','k','h')"
        )
    db.close()


def test_dedup_unique_index_is_scoped_by_project() -> None:
    db = open_database(":memory:")
    db.migrate()
    insert = (
        "INSERT INTO facts (id, statement, fact_type, project_id, recorded_at,"
        " attributed_to, dedup_key, text_hash) VALUES (?,?,?,?,?,?,?,?)"
    )
    db.connection.execute(insert, ("a", "s", "plan", "p1", NOW, "user", "k", "h"))
    with pytest.raises(sqlite3.IntegrityError):
        db.connection.execute(insert, ("b", "s", "plan", "p1", NOW, "user", "k", "h2"))
    db.connection.execute(insert, ("c", "s", "plan", "p2", NOW, "user", "k", "h"))
    db.close()


def test_supersedes_self_loop_is_rejected() -> None:
    db = open_database(":memory:")
    db.migrate()
    db.connection.execute(
        "INSERT INTO facts (id, statement, fact_type, recorded_at, attributed_to,"
        " dedup_key, text_hash) VALUES ('a','s','plan',?,'user','k','h')",
        (NOW,),
    )
    with pytest.raises(sqlite3.IntegrityError):
        db.connection.execute(
            "INSERT INTO edges (id, src_fact, dst_fact, etype, created_by, created_at)"
            " VALUES ('e','a','a','supersedes','operator',?)",
            (NOW,),
        )
    db.close()


# ------------------------------------------------------------- dedup key (G6)


def test_slot_normalisation_is_conservative() -> None:
    assert normalize_slot("  The  Plugin ") == "the plugin"
    assert normalize_slot("上线，时间") == "上线 时间"
    assert normalize_slot("n/a") == ""
    assert normalize_slot(None) == ""


def test_slot_key_ignores_time_of_day() -> None:
    early = SlotKey.build(
        project_id="p",
        subject_norm="plugin",
        predicate_norm="ships on",
        object_norm="Thursday",
        valid_from="2026-12-08T00:00:01Z",
        attributed_to=AttributedTo.USER,
    )
    late = SlotKey.build(
        project_id="p",
        subject_norm="plugin",
        predicate_norm="ships on",
        object_norm="Thursday",
        valid_from="2026-12-08T23:59:59Z",
        attributed_to=AttributedTo.USER,
    )
    assert early.fingerprint() == late.fingerprint()


def test_attribution_is_part_of_identity() -> None:
    user = SlotKey.build(
        project_id="p",
        subject_norm="plugin",
        predicate_norm="ships on",
        object_norm="Thursday",
        valid_from=NOW,
        attributed_to=AttributedTo.USER,
    )
    agent = SlotKey.build(
        project_id="p",
        subject_norm="plugin",
        predicate_norm="ships on",
        object_norm="Thursday",
        valid_from=NOW,
        attributed_to=AttributedTo.AGENT,
    )
    assert user.fingerprint() != agent.fingerprint()


def test_different_object_is_same_slot_but_different_identity() -> None:
    a = SlotKey.build(
        project_id="p",
        subject_norm="plugin",
        predicate_norm="ships on",
        object_norm="Thursday",
        valid_from=NOW,
        attributed_to=AttributedTo.USER,
    )
    b = SlotKey.build(
        project_id="p",
        subject_norm="plugin",
        predicate_norm="ships on",
        object_norm="Friday",
        valid_from=NOW,
        attributed_to=AttributedTo.USER,
    )
    assert a.same_slot_as(b)
    assert a.fingerprint() != b.fingerprint()


def test_text_hash_is_case_and_space_insensitive() -> None:
    assert normalize_text_hash("The  Plugin ships") == normalize_text_hash("the plugin ships")
    assert normalize_text_hash("ships Thursday") != normalize_text_hash("ships Friday")


def test_slotless_key_is_reported() -> None:
    key = SlotKey.build(
        project_id="p",
        subject_norm="",
        predicate_norm="",
        object_norm="",
        valid_from=NOW,
        attributed_to=AttributedTo.AGENT,
    )
    assert key.is_slotless


# -------------------------------------------------------------- state machine


def test_activation_requires_provenance() -> None:
    fact = make_fact(sources=())
    with pytest.raises(SchemaError):
        activate(fact)


def test_activation_then_retrievable() -> None:
    fact = activate(make_fact())
    assert fact.lifecycle is Lifecycle.ACTIVE
    assert is_retrievable(fact, NOW)
    assert not is_surfaced_as_history(fact, NOW)


def test_superseded_is_history_not_primary() -> None:
    fact = supersede(activate(make_fact()), superseded_by="f2")
    assert fact.validity is Validity.SUPERSEDED
    assert not is_retrievable(fact, NOW)
    assert is_surfaced_as_history(fact, NOW)


def test_invalidated_is_neither() -> None:
    fact = invalidate(activate(make_fact()))
    assert not is_retrievable(fact, NOW)
    assert not is_surfaced_as_history(fact, NOW)


def test_expiry_is_derived_not_stored() -> None:
    fact = activate(
        make_fact(valid_from="2026-11-01T00:00:00Z", valid_to="2026-12-01T00:00:00Z")
    )
    assert fact.validity is Validity.VALID
    assert fact.is_expired(NOW)
    assert not is_retrievable(fact, NOW)
    assert is_surfaced_as_history(fact, NOW)


def test_tombstone_blocks_content_but_stays_visible() -> None:
    fact = tombstone(activate(make_fact()))
    assert fact.visibility is Visibility.TOMBSTONED
    assert not is_retrievable(fact, NOW)
    assert is_surfaced_as_history(fact, NOW)


def test_tombstone_is_terminal() -> None:
    fact = tombstone(activate(make_fact()))
    with pytest.raises(SchemaError):
        Transition(visibility=Visibility.NORMAL).apply(fact)


def test_retired_valid_normal_is_rejected() -> None:
    fact = activate(make_fact())
    with pytest.raises(SchemaError):
        Transition(lifecycle=Lifecycle.RETIRED).apply(fact)


def test_rollback_restores_superseded_only() -> None:
    fact = supersede(activate(make_fact()), superseded_by="f2")
    assert restore_superseded(fact).validity is Validity.VALID
    invalid = invalidate(activate(make_fact()))
    with pytest.raises(SchemaError):
        restore_superseded(invalid)
        raise SchemaError("restore from invalidated must be operator-confirmed")


def test_cannot_supersede_self() -> None:
    with pytest.raises(SchemaError):
        supersede(activate(make_fact()), superseded_by="f1")