"""The operator surface for the paths §11 and §7 added.

A subcommand that is not tested is a subcommand whose exit code nobody checked, and the CLI
is the only way an operator reaches governance at all. Each test here asserts the *observable*
effect — the row's state, the exit code, the printed count — rather than that the function was
called.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ams.cli import main
from ams.storage.db import open_database
from ams.store import FactStore, build_fact
from ams.models.fact import FactSource, FactType


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "ams.sqlite3"
    with open_database(path) as database:
        store = FactStore(database)
        _add(store, "插件计划周四上线", subject="插件")
        _add(store, "等评审通过", subject="评审", fact_type=FactType.BLOCKER)
    return path


def _add(
    store: FactStore,
    statement: str,
    *,
    subject: str,
    project_id: str = "p1",
    fact_type: FactType = FactType.PLAN,
) -> str:
    fact = build_fact(
        statement=statement,
        sources=(FactSource(file_path="s.md", block_id="b1", block_hash="h", char_start=0,
                            char_end=max(1, len(statement))),),
        project_id=project_id,
        fact_type=fact_type,
        subject=subject,
        predicate="计划",
        object_=statement,
        valid_from="2026-12-08",
    )
    return store.add(fact).fact.fact_id


def _fact_ids(path: Path) -> list[str]:
    with open_database(path) as database:
        rows = database.connection.execute(
            "SELECT id FROM facts ORDER BY statement"
        ).fetchall()
    return [row[0] for row in rows]


def _visibility(path: Path, fact_id: str) -> str:
    with open_database(path) as database:
        return database.connection.execute(
            "SELECT visibility FROM facts WHERE id = ?", (fact_id,)
        ).fetchone()[0]


# ------------------------------------------------------------------ restrict


def test_restrict_with_a_deadline_exits_zero(db_path: Path, capsys) -> None:
    fact_id = _fact_ids(db_path)[0]
    assert main(["--db", str(db_path), "restrict", fact_id, "--expires", "2026-12-31"]) == 0
    assert _visibility(db_path, fact_id) == "restricted"


def test_expire_reports_what_it_lifted(db_path: Path, capsys) -> None:
    fact_id = _fact_ids(db_path)[0]
    main(["--db", str(db_path), "restrict", fact_id, "--expires", "2026-12-01"])
    capsys.readouterr()

    assert main(["--db", str(db_path), "expire", "--now", "2026-12-08"]) == 0
    assert "lifted 1" in capsys.readouterr().out
    assert _visibility(db_path, fact_id) == "normal"


def test_expire_says_zero_rather_than_nothing(db_path: Path, capsys) -> None:
    """Silence would be indistinguishable from a crash in a script."""
    capsys.readouterr()
    assert main(["--db", str(db_path), "expire"]) == 0
    assert "lifted 0" in capsys.readouterr().out


def test_resurface_lifts_a_restriction(db_path: Path) -> None:
    fact_id = _fact_ids(db_path)[0]
    main(["--db", str(db_path), "restrict", fact_id, "--reason", "secret"])
    assert main(["--db", str(db_path), "resurface", fact_id, "--reason", "ok"]) == 0
    assert _visibility(db_path, fact_id) == "normal"


def test_resurface_refuses_a_tombstone(db_path: Path, capsys) -> None:
    """Exit code is the contract a script reads, so a refusal must not be a 0.

    Asserted on the code and on the message, not on an exception: ``main`` already converts
    errors into ``error: ...`` plus exit 1, and a test that expected a raise would be testing
    the wrong layer and failing against correct behaviour.
    """
    fact_id = _fact_ids(db_path)[0]
    main(["--db", str(db_path), "forget", fact_id, "--reason", "user asked"])
    capsys.readouterr()

    assert main(["--db", str(db_path), "resurface", fact_id]) == 1
    assert "tombstone is terminal" in capsys.readouterr().err
    assert _visibility(db_path, fact_id) == "tombstoned"


# -------------------------------------------------------------- project level


def test_close_project_then_reopen(db_path: Path) -> None:
    ids = _fact_ids(db_path)
    assert main(["--db", str(db_path), "close-project", "p1", "--reason", "ended"]) == 0
    for fact_id in ids:
        assert _visibility(db_path, fact_id) == "restricted"

    assert main(["--db", str(db_path), "reopen-project", "p1", "--reason", "resumed"]) == 0
    for fact_id in ids:
        assert _visibility(db_path, fact_id) == "normal"


# ----------------------------------------------------------------- next


def test_next_prints_blocked_and_ready(db_path: Path, capsys) -> None:
    capsys.readouterr()
    assert main(["--db", str(db_path), "next", "--project", "p1"]) == 0
    out = capsys.readouterr().out
    assert "blocked:" in out
    assert "ready:" in out


def test_next_for_an_empty_project_says_so(db_path: Path, capsys) -> None:
    capsys.readouterr()
    assert main(["--db", str(db_path), "next", "--project", "nope"]) == 0
    assert "nothing blocked" in capsys.readouterr().out


def test_next_emits_json_for_a_plugin(db_path: Path, capsys) -> None:
    capsys.readouterr()
    assert main(["--db", str(db_path), "--json", "next", "--project", "p1"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["project_id"] == "p1"
    assert payload["ready"] or payload["blocked"]


# --------------------------------------------------------------------- qlog


def test_qlog_prints_metrics_without_rows_when_asked(db_path: Path, capsys) -> None:
    capsys.readouterr()
    assert main(["--db", str(db_path), "qlog", "--metrics-only"]) == 0
    out = capsys.readouterr().out
    assert "queries" in out
    assert "view_hit_rate" in out


def test_qlog_emits_json(db_path: Path, capsys) -> None:
    capsys.readouterr()
    assert main(["--db", str(db_path), "--json", "qlog", "--limit", "5"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["metrics"]["queries"] == 0
    assert payload["rows"] == []
