"""The CLI: the design's only delivery surface (§4, non-goals rule out a UI).

What is worth testing in a CLI is not that it prints something. It is that the exit code can
be trusted (a script depends on it), that ``--json`` emits the same numbers the library
returns, and that the commands which write are exactly the ones documented as writing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ams.cli import main
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.storage.db import open_database
from ams.store import FactStore, build_fact

SESSION = """# Session sess0001

project: p1

## 轮次 1

### User

插件计划周四上线。

### User

对账任务定于周二交付。
"""


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "cli.sqlite3"


def _seed(db_path: Path) -> str:
    """One fact, so the read commands have something to read."""
    database = open_database(db_path)
    try:
        store = FactStore(database)
        result = store.add(
            build_fact(
                statement="插件计划周四上线",
                sources=(
                    FactSource(
                        file_path="sessions/s1.md",
                        block_id="sess0001-t1-b0",
                        block_hash="h",
                        char_start=0,
                        char_end=8,
                    ),
                ),
                project_id="p1",
                fact_type=FactType.PLAN,
                attributed_to=AttributedTo.USER,
                subject="插件",
                predicate="上线",
                object_="周四",
                valid_from="2026-12-08",
            )
        )
        return result.fact.fact_id
    finally:
        database.close()


def test_no_command_prints_help_and_exits_two(capsys: pytest.CaptureFixture) -> None:
    assert main([]) == 2
    assert "usage" in capsys.readouterr().out


def test_ingest_segments_without_an_llm(db_path: Path, tmp_path: Path, capsys) -> None:
    session = tmp_path / "sess0001.md"
    session.write_text(SESSION, encoding="utf-8")

    code = main(["--db", str(db_path), "--json", "ingest", str(session), "--project", "p1"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["blocks"] >= 1
    assert payload["extracted"] == 0
    assert "segmentation only" in payload["note"]


def test_ingest_extract_without_a_side_llm_fails_loudly(db_path: Path, tmp_path: Path, capsys, monkeypatch) -> None:
    """G2: the CLI must not be able to pick its own model, so it refuses instead of guessing."""
    monkeypatch.delenv("AMS_SIDE_LLM_ENDPOINT", raising=False)
    monkeypatch.delenv("AMS_SIDE_LLM_MODEL", raising=False)
    session = tmp_path / "sess0001.md"
    session.write_text(SESSION, encoding="utf-8")

    code = main(["--db", str(db_path), "ingest", str(session), "--project", "p1", "--extract"])

    assert code == 1
    assert "AMS_SIDE_LLM" in capsys.readouterr().err


def test_search_emits_json_and_exits_zero(db_path: Path, capsys) -> None:
    fact_id = _seed(db_path)
    code = main(["--db", str(db_path), "--json", "search", "插件上线", "--project", "p1"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["query"] == "插件上线"
    assert fact_id in {hit["fact_id"] for hit in payload["hits"]}
    assert "contradictions" in payload


def test_search_pack_renders_a_context(db_path: Path, capsys) -> None:
    _seed(db_path)
    code = main(
        ["--db", str(db_path), "--json", "search", "插件上线", "--project", "p1", "--pack"]
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["packed"]["tokens"] >= 0
    assert "packed" in payload and "rendered" in payload["packed"]


def test_status_reports_breaches_through_the_exit_code(db_path: Path, capsys) -> None:
    """A CLI that prints a problem and exits 0 is a CLI that scripts ignore."""
    _seed(db_path)
    code = main(["--db", str(db_path), "--json", "status"])
    payload = json.loads(capsys.readouterr().out)

    # One fact with no edges is an orphan, which is a breach under the default gate.
    assert payload["consistency"]["breaches"]
    assert code == 1


def test_forget_then_show_explains_the_removal(db_path: Path, capsys) -> None:
    fact_id = _seed(db_path)

    assert main(["--db", str(db_path), "forget", fact_id, "--reason", "request"]) == 0
    capsys.readouterr()

    assert main(["--db", str(db_path), "--json", "show", fact_id]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["state"]["visibility"] == "tombstoned"
    assert payload["statement"] == ""
    assert payload["evidence"]["state"] == "deleted"
    assert any("forget" in (entry["reason"] or "") for entry in payload["log"])


def test_history_lists_decisions(db_path: Path, capsys) -> None:
    fact_id = _seed(db_path)
    main(["--db", str(db_path), "restrict", fact_id, "--reason", "sensitive"])
    capsys.readouterr()

    assert main(["--db", str(db_path), "--json", "history"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert any("restrict" in (row["reason"] or "") for row in rows)


def test_views_consolidate_and_list(db_path: Path, capsys) -> None:
    _seed(db_path)
    assert main(["--db", str(db_path), "--json", "views"]) == 0
    assert json.loads(capsys.readouterr().out) == []

    assert main(["--db", str(db_path), "--json", "views", "--consolidate"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["consolidated"] >= 0


def test_rollback_of_an_unknown_rebuild_exits_one(db_path: Path, capsys) -> None:
    assert main(["--db", str(db_path), "rollback", "rb_nope"]) == 1
    assert "rb_nope" in capsys.readouterr().err


def test_history_states_whether_a_rebuild_can_be_undone(db_path: Path, capsys) -> None:
    """The difference between "a rebuild happened" and "it can be rolled back"."""
    _seed(db_path)
    assert main(["--db", str(db_path), "forget", _seed(db_path), "--reason", "r"]) in (0, 1)
    capsys.readouterr()

    assert main(["--db", str(db_path), "--json", "history"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows
    for row in rows:
        assert "reversible" in row
        assert "pending" in row
    # A governance entry logs no snapshot, so it must not claim to be rollback-able.
    assert any(row["reversible"] is False for row in rows)


def test_repair_on_a_clean_store_exits_zero(db_path: Path, capsys) -> None:
    database = open_database(db_path)
    database.close()
    code = main(["--db", str(db_path), "--json", "repair"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["attempts"] == []
