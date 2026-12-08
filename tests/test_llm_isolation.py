"""Side LLM isolation and cost-attribution tests.

The isolation rule is the one design constraint that is worthless if it is only
documented: one shared endpoint and extraction quietly runs on the session model.
These tests fail if the guard ever becomes advisory.
"""

from __future__ import annotations

import pytest

from ams.config import Config, LlmConfig, _normalise_endpoint
from ams.errors import AmsError, ConfigError, LlmIsolationError
from ams.llm import PURPOSES, SideLlmClient, parse_json_block
from ams.storage.db import open_database


def fake_transport(*, content: str = '{"ok": true}', usage: tuple[int, int] = (10, 5), fail_times: int = 0):
    """Build a transport that records calls and can fail on demand."""
    calls: list[tuple[str, dict, dict]] = []
    state = {"failures": fail_times}

    def transport(endpoint: str, payload: dict, headers: dict) -> dict:
        calls.append((endpoint, payload, headers))
        if state["failures"] > 0:
            state["failures"] -= 1
            raise ConnectionError("boom")
        return {
            "model": payload["model"],
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]},
        }

    transport.calls = calls  # type: ignore[attr-defined]
    return transport


def make_db():
    db = open_database(":memory:")
    db.migrate()
    return db


# ------------------------------------------------------------------ isolation


def test_same_endpoint_is_rejected_at_config_time() -> None:
    with pytest.raises(LlmIsolationError):
        LlmConfig(
            side_llm_endpoint="http://127.0.0.1:8080/v1",
            side_llm_model="side",
            session_llm_endpoint="http://127.0.0.1:8080/v1",
        )


def test_isolation_ignores_scheme_path_and_trailing_slash() -> None:
    """Same host:port is the same service; a path difference must not launder it."""
    assert _normalise_endpoint("http://LocalHost:8080/v1/") == _normalise_endpoint(
        "https://localhost:8080"
    )
    assert _normalise_endpoint("127.0.0.1:8080") == _normalise_endpoint("http://127.0.0.1:8080/")
    with pytest.raises(LlmIsolationError):
        LlmConfig(
            side_llm_endpoint="http://localhost:8080/v1",
            side_llm_model="side",
            session_llm_endpoint="http://127.0.0.1:8080",
        )


def test_default_ports_are_compared() -> None:
    with pytest.raises(LlmIsolationError):
        LlmConfig(
            side_llm_endpoint="https://api.example.com/v1",
            side_llm_model="side",
            session_llm_endpoint="https://api.example.com/other",
        )


def test_distinct_endpoints_are_accepted() -> None:
    config = LlmConfig(
        side_llm_endpoint="http://127.0.0.1:8081/v1",
        side_llm_model="side",
        session_llm_endpoint="http://127.0.0.1:8080/v1",
    )
    assert config.side_llm_model == "side"


def test_client_rechecks_isolation_on_construction() -> None:
    config = LlmConfig(side_llm_endpoint="http://a:1/v1", side_llm_model="side")
    # A config that later learns about a colliding session endpoint must be refused.
    object.__setattr__(config, "session_llm_endpoint", "http://a:1/v1")
    with pytest.raises(LlmIsolationError):
        SideLlmClient(config, transport=fake_transport())


def test_client_rechecks_isolation_on_every_call() -> None:
    config = LlmConfig(
        side_llm_endpoint="http://a:1/v1",
        side_llm_model="side",
        session_llm_endpoint="http://b:1/v1",
    )
    client = SideLlmClient(config, transport=fake_transport())
    object.__setattr__(config, "session_llm_endpoint", "http://a:1/v1")
    with pytest.raises(LlmIsolationError):
        client.complete(purpose="extract_facts", system="s", user="u")


def test_missing_side_endpoint_is_a_config_error() -> None:
    with pytest.raises(ConfigError):
        LlmConfig(side_llm_endpoint="", side_llm_model="side")


def test_session_endpoint_is_never_contacted() -> None:
    """The only endpoint the transport ever sees is the side endpoint."""
    transport = fake_transport()
    client = SideLlmClient(
        LlmConfig(
            side_llm_endpoint="http://side:9000/v1",
            side_llm_model="side",
            session_llm_endpoint="http://session:9000/v1",
        ),
        transport=transport,
    )
    client.complete(purpose="extract_facts", system="s", user="u")
    assert transport.calls[0][0] == "http://side:9000/v1"


# ------------------------------------------------------------ call accounting


def test_known_purpose_is_required() -> None:
    client = SideLlmClient(
        LlmConfig(side_llm_endpoint="http://a:1", side_llm_model="side"),
        transport=fake_transport(),
    )
    with pytest.raises(AmsError):
        client.complete(purpose="whatever", system="s", user="u")


def test_every_purpose_is_accepted() -> None:
    client = SideLlmClient(
        LlmConfig(side_llm_endpoint="http://a:1", side_llm_model="side"),
        transport=fake_transport(),
    )
    for purpose in PURPOSES:
        client.complete(purpose=purpose, system="s", user="u")
    assert client.call_count == len(PURPOSES)


def test_calls_are_recorded_with_purpose_and_tokens() -> None:
    db = make_db()
    client = SideLlmClient(
        LlmConfig(side_llm_endpoint="http://a:1", side_llm_model="side-model"),
        transport=fake_transport(usage=(120, 40)),
        db=db,
    )
    client.complete(
        purpose="extract_facts", system="sys", user="usr", prompt_version="extract_v1"
    )
    row = db.connection.execute(
        "SELECT purpose, model, prompt_version, tokens_in, tokens_out, ok FROM llm_calls"
    ).fetchone()
    assert tuple(row) == ("extract_facts", "side-model", "extract_v1", 120, 40, 1)
    db.close()


def test_failed_calls_are_recorded_as_failures() -> None:
    db = make_db()
    client = SideLlmClient(
        LlmConfig(side_llm_endpoint="http://a:1", side_llm_model="side", max_retries=1),
        transport=fake_transport(fail_times=99),
        db=db,
    )
    with pytest.raises(AmsError):
        client.complete(purpose="extract_facts", system="s", user="u")
    row = db.connection.execute("SELECT ok FROM llm_calls").fetchone()
    assert row[0] == 0
    db.close()


def test_transient_failure_retries_then_succeeds() -> None:
    db = make_db()
    client = SideLlmClient(
        LlmConfig(side_llm_endpoint="http://a:1", side_llm_model="side", max_retries=2),
        transport=fake_transport(fail_times=2),
        db=db,
    )
    response = client.complete(purpose="extract_facts", system="s", user="u")
    assert response.text == '{"ok": true}'
    assert db.connection.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0] == 1
    db.close()


def test_accounting_failure_does_not_break_the_call() -> None:
    """A missing ledger table must not lose a successful completion."""
    db = make_db()
    db.connection.execute("DROP TABLE llm_calls")
    client = SideLlmClient(
        LlmConfig(side_llm_endpoint="http://a:1", side_llm_model="side"),
        transport=fake_transport(),
        db=db,
    )
    assert client.complete(purpose="extract_facts", system="s", user="u").text
    db.close()


# ---------------------------------------------------------------- JSON parsing


@pytest.mark.parametrize(
    "raw",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        'Here you go:\n{"a": 1}\nHope that helps.',
        "```\n{\"a\": 1}\n```",
    ],
)
def test_json_parsing_tolerates_fences_and_preamble(raw: str) -> None:
    assert parse_json_block(raw) == {"a": 1}


def test_json_parsing_handles_arrays() -> None:
    assert parse_json_block('```json\n[1, 2]\n```') == [1, 2]


def test_non_json_is_rejected() -> None:
    with pytest.raises(AmsError):
        parse_json_block("no json here at all")


def test_complete_json_returns_parsed_document() -> None:
    client = SideLlmClient(
        LlmConfig(side_llm_endpoint="http://a:1", side_llm_model="side"),
        transport=fake_transport(content='```json\n{"facts": []}\n```'),
    )
    assert client.complete_json(purpose="extract_facts", system="s", user="u") == {"facts": []}


# ---------------------------------------------------------------------- Config


def test_config_rejects_inverted_block_bounds() -> None:
    with pytest.raises(ConfigError):
        Config(
            db_path="x.sqlite3",
            llm=LlmConfig(side_llm_endpoint="http://a:1", side_llm_model="side"),
            max_block_tokens=10,
            min_block_tokens=64,
        )


def test_config_from_env_requires_side_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AMS_SIDE_LLM_ENDPOINT", raising=False)
    monkeypatch.delenv("AMS_SIDE_LLM_MODEL", raising=False)
    with pytest.raises(ConfigError):
        Config.from_env(db_path="x.sqlite3")


def test_config_from_env_reads_side_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMS_SIDE_LLM_ENDPOINT", "http://side:1/v1")
    monkeypatch.setenv("AMS_SIDE_LLM_MODEL", "side-model")
    monkeypatch.setenv("AMS_SESSION_LLM_ENDPOINT", "http://session:2/v1")
    config = Config.from_env(db_path="x.sqlite3")
    assert config.llm.side_llm_model == "side-model"
    assert config.llm.session_llm_endpoint == "http://session:2/v1"


def test_config_from_env_rejects_identical_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMS_SIDE_LLM_ENDPOINT", "http://same:1/v1")
    monkeypatch.setenv("AMS_SIDE_LLM_MODEL", "side-model")
    monkeypatch.setenv("AMS_SESSION_LLM_ENDPOINT", "http://same:1/v1")
    with pytest.raises(LlmIsolationError):
        Config.from_env(db_path="x.sqlite3")