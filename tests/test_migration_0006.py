"""Migration 0006: the upgrade path from a pre-governance database.

The failure this prevents is the one that only appears on a real deployment: a fresh
``migrate()`` from zero is exercised by every other test, so a migration that works only from
zero passes the whole suite. What a user actually does is upgrade a file that already holds
facts, and that is the path asserted here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ams.models.fact import FactSource, FactType
from ams.storage.db import MIGRATIONS_DIR, Database, latest_version
from ams.store import FactStore, build_fact


def _db_at_version(path: Path, version: int) -> Database:
    """Build a database by applying the first ``version`` migrations only.

    Done by hand rather than by a helper in the product, because the point is to reproduce
    what an older release left on disk — including the ``schema_meta`` row it wrote.
    """
    database = Database.open(path)
    database.connection.execute(
        "CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    for script in sorted(MIGRATIONS_DIR.glob("*.sql")):
        number = int(script.name.split("_", 1)[0])
        if number > version:
            break
        body = script.read_text(encoding="utf-8")
        bump = (
            "INSERT INTO schema_meta (key, value) VALUES ('version', '%d') "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value;" % number
        )
        database.connection.executescript(f"BEGIN IMMEDIATE;\n{body}\n{bump}\nCOMMIT;")
    return database


def _add(store: FactStore) -> str:
    fact = build_fact(
        statement="插件计划周四上线",
        sources=(FactSource(file_path="s.md", block_id="b1", block_hash="h", char_start=0,
                            char_end=10),),
        project_id="p1",
        fact_type=FactType.PLAN,
        subject="插件",
        predicate="计划",
        object_="周四",
        valid_from="2026-12-08",
    )
    return store.add(fact).fact.fact_id


def test_upgrading_preserves_existing_facts(tmp_path: Path) -> None:
    """A migration that loses rows is not a migration, it is a data loss event."""
    path = tmp_path / "old.sqlite3"
    old = _db_at_version(path, 5)
    fact_id = _add(FactStore(old))
    old.close()

    upgraded = Database.open(path)
    applied = upgraded.migrate()
    assert applied == ["0006_governance_and_qlog.sql"]
    assert upgraded.version == latest_version()
    try:
        store = FactStore(upgraded)
        assert store.get(fact_id) is not None
        assert store.get(fact_id).statement == "插件计划周四上线"
    finally:
        upgraded.close()


def test_the_upgrade_adds_the_query_log(upgraded_store: FactStore) -> None:
    row = upgraded_store.db.connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'qlog'"
    ).fetchone()
    assert row is not None


def test_the_upgrade_adds_the_visibility_reason_column(upgraded_store: FactStore) -> None:
    """The column is what makes ``reopen_project`` able to tell its own work apart."""
    columns = {
        row["name"]
        for row in upgraded_store.db.connection.execute("PRAGMA table_info(facts)").fetchall()
    }
    assert "visibility_reason" in columns


def test_existing_rows_get_an_empty_reason(upgraded_store: FactStore) -> None:
    """A NOT NULL column with no default would have failed the ALTER on a populated table."""
    fact_id = _add(upgraded_store)
    assert upgraded_store.db.connection.execute(
        "SELECT visibility_reason FROM facts WHERE id = ?", (fact_id,)
    ).fetchone()[0] == ""


def test_migrating_twice_is_a_no_op(upgraded_store: FactStore) -> None:
    assert upgraded_store.db.migrate() == []


@pytest.fixture()
def upgraded_store(tmp_path: Path) -> FactStore:
    path = tmp_path / "old.sqlite3"
    _db_at_version(path, 5).close()
    database = Database.open(path)
    database.migrate()
    try:
        yield FactStore(database)
    finally:
        database.close()
