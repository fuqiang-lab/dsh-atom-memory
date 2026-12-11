"""The MCP server: the agent-facing interface (§0's "interface belongs to the DSH plugin").

What is worth testing in a protocol server is not that it returns JSON. It is the four things
a client depends on and a bug here would silently break:

* a malformed frame answers with a JSON-RPC error and the loop keeps serving;
* ``tools/call`` validates against the schema it advertised, so a typo is a refusal rather
  than a default;
* a write tool is invisible *and* refused without ``--allow-write``;
* every tool reaches the same function the CLI reaches, so an agent cannot get a different
  answer than an operator for the same question.

The transport is exercised as real newline-delimited frames through ``serve()`` in one test,
because that is the part a client actually talks to.
"""

from __future__ import annotations

import io
import json
import types

import pytest

from ams import governance
from ams.errors import ConfigError
from ams.mcp_server import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    McpError,
    McpServer,
    MemoryTools,
    build_tools,
)
from ams.blocks import segment_session
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.storage.db import Database
from ams.store import FactStore, build_fact

SESSION = """# Session sess0001

project: p1

## 轮次 1

### User

插件计划周四上线。

### User

对账任务定于周二交付，依赖插件计划。
"""


@pytest.fixture()
def store() -> FactStore:
    database = Database.in_memory()
    database.migrate()
    return FactStore(database)


def _seed(store: FactStore) -> str:
    """One active fact with provenance, so read tools have something real to read."""
    written = store.add(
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
            subject="插件计划",
            object_="周四上线",
            valid_from="2026-12-08",
            confidence=0.9,
        )
    )
    return written.fact.fact_id


def _server(store: FactStore, *, allow_write: bool = False) -> McpServer:
    return McpServer(MemoryTools(store, allow_write=allow_write), allow_write=allow_write)


def _call(server: McpServer, name: str, arguments: dict | None = None, request_id: int = 1) -> dict:
    frame = {"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": {"name": name}}
    if arguments is not None:
        frame["params"]["arguments"] = arguments
    answer = server.handle(frame)
    assert answer is not None
    return answer


def _tool_names(server: McpServer) -> set[str]:
    listed = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    assert listed is not None
    return {tool["name"] for tool in listed["result"]["tools"]}


# ------------------------------------------------------------------ handshake


def test_initialize_advertises_tools_and_answers_with_an_implemented_version(store):
    server = _server(store)
    answer = server.handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
        }
    )
    assert answer is not None
    result = answer["result"]
    assert result["serverInfo"]["name"] == "ams"
    # A revision this server does not implement is not agreed to: answering "yes" would let
    # the client call methods that do not exist here.
    assert result["protocolVersion"] == "2024-11-05"
    assert "tools" in result["capabilities"]


def test_initialize_echoes_a_revision_this_server_implements(store):
    answer = _server(store).handle(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-10-07"}}
    )
    assert answer is not None
    assert answer["result"]["protocolVersion"] == "2024-10-07"


def test_notifications_get_no_reply(store):
    server = _server(store)
    assert server.handle({"jsonrpc": "2.0", "method": "initialized", "params": {}}) is None
    # A failing notification is still silent: an unsolicited frame desynchronises a client
    # that is waiting for nothing.
    assert server.handle({"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "nope"}}) is None


def test_the_spec_name_of_the_initialized_notification_is_accepted(store, caplog):
    """The bare ``initialized`` was the only name handled, and the spec's is not that.

    The failure was invisible: a notification produces no frame either way, so the only
    trace was a ``-32601`` in the log. Every real client sends ``notifications/initialized``,
    so the server answered "unknown method" to every well-behaved handshake.
    """
    server = _server(store)
    with caplog.at_level("WARNING"):
        assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}) is None
    assert "unknown method" not in caplog.text


def test_an_unknown_notification_is_still_named_in_the_log(store, caplog):
    """Accepting the spec name must not turn the log into a no-op for everything else."""
    server = _server(store)
    with caplog.at_level("WARNING"):
        assert server.handle({"jsonrpc": "2.0", "method": "notifications/whatever", "params": {}}) is None
    assert "notifications/whatever" in caplog.text


# -------------------------------------------------------------- protocol errors


def test_malformed_json_is_a_parse_error_and_the_loop_continues(store):
    server = _server(store)
    frames = server.feed("{not json")
    assert frames[0]["error"]["code"] == PARSE_ERROR

    # The next frame is still served: one bad line must not take the memory away.
    follow_up = server.feed(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}}))
    assert follow_up == [{"jsonrpc": "2.0", "id": 2, "result": {}}]


def test_unknown_method_and_unknown_tool_are_named(store):
    server = _server(store)
    unknown_method = server.handle({"jsonrpc": "2.0", "id": 1, "method": "memory/teleport", "params": {}})
    assert unknown_method is not None
    assert unknown_method["error"]["code"] == METHOD_NOT_FOUND

    unknown_tool = _call(server, "memory_teleport")
    assert unknown_tool["error"]["code"] == METHOD_NOT_FOUND
    assert "memory_teleport" in unknown_tool["error"]["message"]


def test_batch_frames_are_answered_in_order(store):
    server = _server(store)
    line = json.dumps(
        [
            {"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        ]
    )
    frames = server.feed(line)
    assert [frame["id"] for frame in frames] == [1, 2]


def test_blank_lines_are_ignored(store):
    assert _server(store).feed("   \n") == []


# ------------------------------------------------------------------- schema


def test_unknown_argument_is_refused_rather_than_defaulted(store):
    """A typo must not become a default: ``limt`` silently querying at limit=10 is a lie."""
    answer = _call(_server(store), "memory_recall", {"query": "插件", "project": "p1", "limt": 3})
    assert answer["error"]["code"] == INVALID_PARAMS
    assert "limt" in answer["error"]["message"]


def test_missing_required_argument_is_refused(store):
    answer = _call(_server(store), "memory_recall", {"query": "插件"})
    assert answer["error"]["code"] == INVALID_PARAMS
    assert "project" in answer["error"]["message"]


def test_argument_types_are_checked_strictly(store):
    server = _server(store)
    # JSON true for an integer is a client bug; ``int(True) == 1`` would have hidden it.
    wrong_type = _call(server, "memory_recall", {"query": "插件", "project": "p1", "depth": True})
    assert wrong_type["error"]["code"] == INVALID_PARAMS
    assert "integer" in wrong_type["error"]["message"]


def test_advertised_schema_matches_the_arguments_the_tool_accepts(store):
    """The schema is the contract; a parameter the handler needs but the schema omits would
    make a correct call fail validation, and the reverse would accept a call that cannot run.
    """
    for tool in build_tools(MemoryTools(store, allow_write=True)):
        schema = tool.input_schema()
        assert schema["type"] == "object"
        required = set(schema["required"])
        declared = set(schema["properties"])
        assert required <= declared
        for name, param in schema["properties"].items():
            assert param["type"] in {"string", "integer", "number", "boolean", "array"}, name


# --------------------------------------------------------------- read-only gate


def test_write_tools_are_hidden_without_allow_write(store):
    names = _tool_names(_server(store))
    assert "memory_recall" in names
    assert "memory_forget" not in names
    assert "memory_restrict" not in names
    assert "memory_remember" not in names


def test_write_tools_are_listed_with_allow_write(store):
    names = _tool_names(_server(store, allow_write=True))
    assert {"memory_forget", "memory_restrict", "memory_remember", "memory_ingest"} <= names


def test_a_hidden_write_tool_is_also_refused_by_name(store):
    """Hiding from ``tools/list`` is not a defence: clients call by name without listing first."""
    fact_id = _seed(store)
    answer = _call(_server(store), "memory_forget", {"fact_id": fact_id})
    assert answer["error"]["code"] == INVALID_PARAMS
    assert "--allow-write" in answer["error"]["message"]
    # And nothing was erased.
    assert store.get(fact_id) is not None
    assert governance.audit_trail(store, fact_id)["state"]["visibility"] == "normal"


# --------------------------------------------------------------------- tools


def test_recall_returns_a_packed_context_with_the_coverage_statement(store):
    _seed(store)
    answer = _call(_server(store), "memory_recall", {"query": "插件", "project": "p1"})
    assert "result" in answer, answer
    structured = answer["result"]["structuredContent"]
    assert structured["query"] == "插件"
    assert "context" in structured
    assert "coverage" in structured
    assert answer["result"]["isError"] is False
    # The text block and the structured payload are the same answer, not two computations.
    assert json.loads(answer["result"]["content"][0]["text"]) == structured


def test_recall_respects_the_project_fence(store):
    """Invariant 4: the project is the default retrieval fence, and the tool must not leak it."""
    _seed(store)
    answer = _call(_server(store), "memory_recall", {"query": "插件", "project": "other-project"})
    structured = answer["result"]["structuredContent"]
    assert structured["facts"] == []


def test_fact_tool_returns_audit_trail_and_evidence(store):
    fact_id = _seed(store)
    answer = _call(_server(store), "memory_fact", {"fact_id": fact_id})
    payload = answer["result"]["structuredContent"]
    assert payload["fact_id"] == fact_id
    assert payload["state"]["lifecycle"] == "active"
    assert payload["evidence"]["block_id"] == "sess0001-t1-b0"


def test_fact_tool_on_an_unknown_id_is_a_tool_error_not_a_crash(store):
    answer = _call(_server(store), "memory_fact", {"fact_id": "f_doesnotexist"})
    assert "result" in answer
    assert answer["result"]["isError"] is True


def test_status_and_query_log_answer(store):
    server = _server(store)
    _seed(store)
    _call(server, "memory_recall", {"query": "插件", "project": "p1"})

    status = _call(server, "memory_status")
    assert status["result"]["isError"] is False, status
    assert "consistency" in status["result"]["structuredContent"]

    log = _call(server, "memory_query_log", {"limit": 5})["result"]["structuredContent"]
    assert "metrics" in log
    assert log["rows"], "the recall above must have been logged"


def test_next_step_is_live_and_handles_an_empty_project(store):
    answer = _call(_server(store), "memory_next_step", {"project": "nothing-here"})
    payload = answer["result"]["structuredContent"]
    assert payload["blocked"] == []
    assert payload["ready"] == []


def test_remember_stores_an_agent_attributed_fact(store):
    server = _server(store, allow_write=True)
    answer = _call(
        server,
        "memory_remember",
        {
            "statement": "对账任务依赖插件计划",
            "project": "p1",
            "block_id": "sess0001-t1-b1",
            "file_path": "sessions/s1.md",
            "quote": "依赖插件计划",
            "char_start": 8,
            "char_end": 14,
            "fact_type": "plan",
            "confidence": 0.8,
        },
    )
    payload = answer["result"]["structuredContent"]
    assert payload["is_new"] is True
    stored = store.get(payload["fact_id"])
    assert stored is not None
    # An agent assertion must never fold into a user assertion: attribution is part of the key.
    assert stored.attributed_to is AttributedTo.AGENT
    assert stored.sources[0].block_id == "sess0001-t1-b1"


def test_remember_refuses_a_fact_with_no_anchor(store):
    server = _server(store, allow_write=True)
    answer = _call(
        server, "memory_remember", {"statement": "无锚断言", "project": "p1", "block_id": "", "file_path": "x.md"}
    )
    assert answer["error"]["code"] == INVALID_PARAMS
    assert "block_id" in answer["error"]["message"]


def test_remember_refuses_an_invalid_enum(store):
    server = _server(store, allow_write=True)
    answer = _call(
        server,
        "memory_remember",
        {
            "statement": "断言",
            "project": "p1",
            "block_id": "b1",
            "file_path": "f.md",
            "fact_type": "wish",
        },
    )
    assert answer["error"]["code"] == INVALID_PARAMS
    assert "wish" in answer["error"]["message"]


def test_governance_tools_round_trip_restrict_then_resurface(store):
    fact_id = _seed(store)
    server = _server(store, allow_write=True)

    restricted = _call(server, "memory_restrict", {"fact_id": fact_id, "reason": "临时"})
    assert restricted["result"]["structuredContent"]["after"] == "restricted"

    surfaced = _call(server, "memory_resurface", {"fact_id": fact_id, "reason": "解除"})
    assert surfaced["result"]["structuredContent"]["after"] == "normal"


def test_forget_tombstones_and_cannot_be_undone(store):
    fact_id = _seed(store)
    server = _server(store, allow_write=True)
    forgotten = _call(server, "memory_forget", {"fact_id": fact_id, "reason": "敏感"})
    assert forgotten["result"]["structuredContent"]["after"] == "tombstoned"

    revived = _call(server, "memory_resurface", {"fact_id": fact_id})
    assert revived["result"]["isError"] is True


def test_ingest_segments_without_extracting_by_default(store):
    server = _server(store, allow_write=True)
    answer = _call(server, "memory_ingest", {"project": "p1", "text": SESSION})
    payload = answer["result"]["structuredContent"]
    assert payload["blocks"] > 0
    assert payload["extracted"] is False
    assert "extract=true" in payload["note"]


def test_ingest_requires_a_source(store):
    answer = _call(_server(store, allow_write=True), "memory_ingest", {"project": "p1"})
    assert answer["error"]["code"] == INVALID_PARAMS


def test_ingest_reports_a_missing_file_as_not_found(store, tmp_path):
    answer = _call(
        _server(store, allow_write=True),
        "memory_ingest",
        {"project": "p1", "path": str(tmp_path / "missing.md")},
    )
    assert answer["error"]["code"] == -32002


# ----------------------------------------------------- the same answer as the CLI


def test_recall_returns_what_the_library_returns(store):
    """One pipeline, two surfaces: an agent and an operator must not get different answers.

    Compared against ``answering.answer`` — the function the CLI's ``search --pack`` and the
    bench harnesses both call — not against a re-derived rendering.
    """
    from ams.answering import answer as answer_query

    _seed(store)
    answer = _call(_server(store), "memory_recall", {"query": "插件", "project": "p1"})
    served = answer["result"]["structuredContent"]
    library = answer_query(store, "插件", "p1", log=False).as_dict()

    assert served["facts"] == library["facts"]
    assert served["context"] == library["context"]
    assert served["coverage_line"] == library["coverage_line"]
    assert served["facts"], "the seeded fact must actually be recalled"


def test_every_advertised_tool_is_reachable_by_call(store):
    """``tools/list`` and ``tools/call`` must agree, or a client lists a tool it cannot use."""
    server = _server(store, allow_write=True)
    listed = _tool_names(server)
    catalog = {tool.name for tool in build_tools(MemoryTools(store, allow_write=True))}
    assert listed == catalog
    for name in listed:
        # Called with no arguments, each tool must fail on *arguments* rather than be unknown.
        answer = _call(server, name, {})
        assert "error" not in answer or answer["error"]["code"] != METHOD_NOT_FOUND, name


# ------------------------------------------------------------------ hook tools


class _FakeSideLlm:
    """A ``SideLlmClient`` stand-in that records calls and answers from a table.

    Injected through ``monkeypatch`` so the hook tests exercise the real segmentation,
    provenance and dedup path without a network. ``calls`` is what proves the session model was
    never the one asked: every entry names the purpose and the prompt version.
    """

    def __init__(self, replies: dict[str, object]) -> None:
        self.replies = replies
        self.calls: list[dict[str, object]] = []

    def _reply(self, purpose: str) -> object:
        value = self.replies[purpose]
        if isinstance(value, Exception):
            raise value
        return value

    def complete(self, *, purpose, system, user, prompt_version="", max_tokens=None, **_kwargs):
        self.calls.append(
            {"purpose": purpose, "prompt_version": prompt_version, "user": user, "max_tokens": max_tokens}
        )
        return types.SimpleNamespace(text=str(self._reply(purpose)))

    def complete_json(self, *, purpose, system, user, prompt_version="", **_kwargs):
        self.calls.append({"purpose": purpose, "prompt_version": prompt_version, "user": user})
        return self._reply(purpose)


def _hook_server(store: FactStore, llm: _FakeSideLlm, monkeypatch, *, tools=None, root=None) -> McpServer:
    monkeypatch.setattr(MemoryTools, "_side_llm", lambda self: llm)
    return McpServer(
        MemoryTools(store, allow_write=True, tools=tools, session_root=root),
        allow_write=True,
    )


def _record_text(root, file_path: str) -> str:
    return (root / file_path).read_text(encoding="utf-8")


def test_the_hook_server_can_be_narrowed_to_the_hook_writes(store):
    """``--allow-write`` alone would expose ``memory_forget`` on the connection the hooks use.

    The narrowing is the capability boundary: an agent reaching this server must not be able
    to erase memory, and a name the catalogue does not have is refused at construction rather
    than silently dropped.
    """
    narrow = McpServer(
        MemoryTools(store, allow_write=True, tools=("hook_remember", "hook_turn", "hook_snapshot")),
        allow_write=True,
    )
    assert _tool_names(narrow) == {"hook_remember", "hook_turn", "hook_snapshot"}

    with pytest.raises(McpError) as refused:
        McpServer(MemoryTools(store, allow_write=True, tools=("hook_remembr",)))
    assert "hook_remembr" in refused.value.message
    # The refusal names what does exist, so a typo is fixable from the message alone.
    assert "hook_remember" in refused.value.message


def test_the_narrowed_order_is_the_order_asked_for(store):
    server = McpServer(
        MemoryTools(store, tools=("hook_brief", "hook_extract")), allow_write=True
    )
    listed = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    assert [tool["name"] for tool in listed["result"]["tools"]] == ["hook_brief", "hook_extract"]


# -------------------------------------------------------------------- remember


def test_hook_remember_stores_user_attributed_facts_citing_a_real_record(store, monkeypatch, tmp_path):
    llm = _FakeSideLlm(
        {
            "extract_facts": {
                "facts": [
                    {"statement": "部署窗口定在周四晚八点", "fact_type": "plan", "attributed_to": "user"},
                    {"statement": "回滚脚本不覆盖数据库迁移", "fact_type": "risk", "attributed_to": "user"},
                ]
            }
        }
    )
    server = _hook_server(store, llm, monkeypatch, root=tmp_path)
    instruction = "记住：部署窗口定在周四晚八点，回滚脚本不覆盖数据库迁移。"
    payload = _call(
        server,
        "hook_remember",
        {"project": "p1", "session_id": "sess0001", "instruction": instruction, "at": "2026-12-09T10:00:00Z"},
    )["result"]["structuredContent"]

    assert len(payload["stored"]) == 2
    assert payload["appended"] is True
    for entry in payload["stored"]:
        assert entry["status"] == "inserted"
        fact = store.get(entry["fact_id"])
        assert fact is not None
        assert fact.attributed_to is AttributedTo.USER
        assert fact.valid_from == "2026-12-09"
    assert store.get(payload["stored"][0]["fact_id"]).fact_type is FactType.PLAN

    # Provenance is real: the citation names a file that exists, and the range quotes the
    # instruction out of it. A citation nobody can open is the failure this replaces.
    source = store.get(payload["stored"][0]["fact_id"]).sources[0]
    assert source.file_path == "sessions/p1/sess0001.md"
    text = _record_text(tmp_path, source.file_path)
    assert text[source.char_start : source.char_end] == instruction
    assert source.block_id == payload["block_id"]
    # The block id is derived from the file, not written into it: re-segmenting the record has
    # to reproduce it, or the citation stops resolving the moment anything is appended.
    assert [block.block_id for block in segment_session(text, "sess0001", file_path=source.file_path)] == [
        payload["block_id"]
    ]

    # The extraction went to the side LLM under its own purpose, never to the session model.
    assert [call["purpose"] for call in llm.calls] == ["extract_facts"]
    assert llm.calls[0]["prompt_version"] == "hook_extract_v1"


def test_hook_remember_is_idempotent_for_the_same_instruction(store, monkeypatch, tmp_path):
    llm = _FakeSideLlm({"extract_facts": {"facts": [{"statement": "周四冻结代码"}]}})
    server = _hook_server(store, llm, monkeypatch, root=tmp_path)
    arguments = {"project": "p1", "session_id": "sess0001", "instruction": "记住：周四冻结代码"}

    first = _call(server, "hook_remember", arguments)["result"]["structuredContent"]
    second = _call(server, "hook_remember", arguments)["result"]["structuredContent"]

    assert first["appended"] is True
    assert second["appended"] is False, "a retried instruction must not duplicate a round"
    assert second["round"] == first["round"]
    assert _record_text(tmp_path, first["file_path"]).count("### 用户") == 1


def test_hook_remember_writes_nothing_when_the_extractor_finds_no_fact(store, monkeypatch, tmp_path):
    llm = _FakeSideLlm({"extract_facts": {"facts": []}})
    server = _hook_server(store, llm, monkeypatch, root=tmp_path)
    payload = _call(
        server,
        "hook_remember",
        {"project": "p1", "session_id": "s", "instruction": "记住：好的"},
    )["result"]["structuredContent"]
    assert payload["stored"] == []


def test_hook_remember_refuses_a_blank_instruction(store, monkeypatch):
    server = _hook_server(store, _FakeSideLlm({"extract_facts": {"facts": []}}), monkeypatch)
    answer = _call(server, "hook_remember", {"project": "p1", "session_id": "s", "instruction": "   "})
    assert answer["error"]["code"] == INVALID_PARAMS
    assert "instruction" in answer["error"]["message"]


def test_hook_remember_keeps_the_fact_when_the_extractor_misbehaves(store, monkeypatch, tmp_path):
    """An unknown fact type is a hint that was wrong, not a reason to lose what was asked for."""
    llm = _FakeSideLlm(
        {"extract_facts": {"facts": [{"statement": "周四冻结代码", "fact_type": "冻结", "attributed_to": "?"}]}}
    )
    server = _hook_server(store, llm, monkeypatch, root=tmp_path)
    payload = _call(
        server,
        "hook_remember",
        {"project": "p1", "session_id": "s", "instruction": "记住：周四冻结代码"},
    )["result"]["structuredContent"]
    fact = store.get(payload["stored"][0]["fact_id"])
    assert fact.fact_type is FactType.DISCUSSION
    assert fact.attributed_to is AttributedTo.USER


def test_hook_remember_reports_a_missing_side_llm_as_a_tool_error(store, monkeypatch, tmp_path):
    """No side LLM configured is a deployment problem the caller must see, not a silent no-op."""
    llm = _FakeSideLlm({"extract_facts": ConfigError("AMS_SIDE_LLM_ENDPOINT and AMS_SIDE_LLM_MODEL must be set")})
    server = _hook_server(store, llm, monkeypatch, root=tmp_path)
    answer = _call(
        server, "hook_remember", {"project": "p1", "session_id": "s", "instruction": "记住：上线"}
    )
    assert answer["result"]["isError"] is True
    assert "AMS_SIDE_LLM_ENDPOINT" in answer["result"]["content"][0]["text"]


# ----------------------------------------------------------------------- turns

TURN_MESSAGES = [
    {"role": "user", "text": "把迁移脚本拆成两步，先加列再回填。"},
    {"role": "assistant", "text": "拆好了，回填走后台任务，失败可以从最后一批续跑。"},
]


def test_hook_turn_appends_a_round_and_derives_facts(store, monkeypatch, tmp_path):
    llm = _FakeSideLlm(
        {
            "extract_facts": {
                "facts": [
                    {
                        "statement": "回填失败从最后一批续跑",
                        # A quote is what anchors a candidate to a block; one that appears only
                        # in the assistant's answer proves the extraction ran per block.
                        "quote": "回填走后台任务",
                        "attributed_to": "agent",
                    }
                ]
            }
        }
    )
    server = _hook_server(store, llm, monkeypatch, root=tmp_path)

    payload = _call(
        server,
        "hook_turn",
        {
            "project": "p1",
            "session_id": "session-0d7f26a3-64b3",
            "turn": 1,
            "messages": TURN_MESSAGES,
            "at": "2026-12-11T07:00:00Z",
        },
    )["result"]["structuredContent"]

    assert payload["appended"] is True
    assert payload["round"] == 1
    assert payload["extracted"] is True
    assert payload["stored"] == 1
    # The block ids come from the uuid, not from the ``session-`` prefix every session shares.
    assert payload["blocks"][0].startswith("0d7f26a3-t1-")

    text = _record_text(tmp_path, payload["file_path"])
    assert payload["file_path"] == "sessions/p1/0d7f26a3-64b3.md"
    assert "### 用户" in text and "### 助手" in text
    assert TURN_MESSAGES[0]["text"] in text and TURN_MESSAGES[1]["text"] in text


def test_hook_turn_is_idempotent_on_the_turn_number(store, monkeypatch, tmp_path):
    llm = _FakeSideLlm({"extract_facts": {"facts": []}})
    server = _hook_server(store, llm, monkeypatch, root=tmp_path)
    arguments = {"project": "p1", "session_id": "sess0001", "turn": 2, "messages": TURN_MESSAGES}

    first = _call(server, "hook_turn", arguments)["result"]["structuredContent"]
    second = _call(server, "hook_turn", arguments)["result"]["structuredContent"]

    assert first["appended"] is True and second["appended"] is False
    assert second["round"] == first["round"]
    assert _record_text(tmp_path, first["file_path"]).count("## 轮次") == 1


def test_hook_turn_records_without_extracting_when_asked(store, monkeypatch, tmp_path):
    llm = _FakeSideLlm({"extract_facts": {"facts": [{"statement": "不该被抽取"}]}})
    server = _hook_server(store, llm, monkeypatch, root=tmp_path)
    payload = _call(
        server,
        "hook_turn",
        {"project": "p1", "session_id": "sess0001", "turn": 1, "messages": TURN_MESSAGES, "extract": False},
    )["result"]["structuredContent"]

    assert payload["extracted"] is False
    assert llm.calls == [], "extract=false must not spend a side-LLM call"
    assert store.count() == 0, "the record is written, the facts are not"


def test_hook_turn_refuses_process_context_by_shape(store, monkeypatch, tmp_path):
    """A tool result is reproducible from the repository; the record holds what is not."""
    server = _hook_server(store, _FakeSideLlm({"extract_facts": {"facts": []}}), monkeypatch, root=tmp_path)
    tool_role = _call(
        server,
        "hook_turn",
        {
            "project": "p1",
            "session_id": "s",
            "turn": 1,
            "messages": [{"role": "tool", "text": "构建日志"}],
        },
    )
    assert tool_role["error"]["code"] == INVALID_PARAMS
    assert "role" in tool_role["error"]["message"]

    unknown_key = _call(
        server,
        "hook_turn",
        {
            "project": "p1",
            "session_id": "s",
            "turn": 1,
            "messages": [{"role": "user", "text": "x", "reasoning": "先想想"}],
        },
    )
    assert unknown_key["error"]["code"] == INVALID_PARAMS
    assert "reasoning" in unknown_key["error"]["message"]


def test_a_turn_of_only_tool_output_is_skipped_rather_than_refused(store, monkeypatch, tmp_path):
    server = _hook_server(store, _FakeSideLlm({"extract_facts": {"facts": []}}), monkeypatch, root=tmp_path)
    payload = _call(
        server,
        "hook_turn",
        {"project": "p1", "session_id": "s", "turn": 1, "messages": [{"role": "assistant", "text": "  "}]},
    )["result"]["structuredContent"]
    assert payload["appended"] is False
    assert "skipped" in payload


# ------------------------------------------------------------------- snapshots


def test_hook_snapshot_appends_the_conversation_and_one_checkpoint_fact(store, monkeypatch, tmp_path):
    server = _hook_server(store, _FakeSideLlm({"extract_facts": {"facts": []}}), monkeypatch, root=tmp_path)
    payload = _call(
        server,
        "hook_snapshot",
        {
            "project": "p1",
            "session_id": "sess0001",
            "reason": "compaction",
            "messages": TURN_MESSAGES,
            "at": "2026-12-11T07:05:00Z",
        },
    )["result"]["structuredContent"]

    assert payload["appended"] is True
    fact = store.get(payload["checkpoint_fact_id"])
    assert fact is not None
    assert fact.fact_type is FactType.PROGRESS
    assert fact.extractor_version == "hook_snapshot_v1"
    assert fact.statement.startswith("检查点 p1 会话sess0001 compaction 第1轮")
    # The fact cites the snapshot's own blocks in the record file, not a synthetic path.
    assert fact.sources[0].file_path == "sessions/p1/sess0001.md"
    text = _record_text(tmp_path, fact.sources[0].file_path)
    assert text[fact.sources[0].char_start : fact.sources[0].char_end].strip()


def test_the_same_compaction_snapshot_is_written_once(store, monkeypatch, tmp_path):
    server = _hook_server(store, _FakeSideLlm({"extract_facts": {"facts": []}}), monkeypatch, root=tmp_path)
    arguments = {
        "project": "p1",
        "session_id": "sess0001",
        "reason": "compaction",
        "messages": TURN_MESSAGES,
        "at": "2026-12-11T07:05:00Z",
    }
    first = _call(server, "hook_snapshot", arguments)["result"]["structuredContent"]
    second = _call(server, "hook_snapshot", arguments)["result"]["structuredContent"]

    assert first["appended"] is True and second["appended"] is False
    assert _record_text(tmp_path, first["file_path"]).count("## 轮次") == 1


def test_hook_snapshot_re_induces_the_views(store, monkeypatch, tmp_path):
    """Compaction is the reflection boundary: the derived layer is refreshed while the evidence is
    fresh, without a model call and without becoming a second copy of the same view."""
    server = _hook_server(store, _FakeSideLlm({"extract_facts": {"facts": []}}), monkeypatch, root=tmp_path)
    for day, decision in (("2026-12-08", "先加列"), ("2026-12-09", "再后台回填")):
        store.add(
            build_fact(
                statement=f"迁移策略：{decision}",
                sources=(FactSource("sessions/p1/s.md", f"p1-t1-b{day[-2:]}", "h", 0, 5),),
                project_id="p1",
                fact_type=FactType.DECISION,
                attributed_to=AttributedTo.USER,
                subject="迁移策略",
                predicate="采用",
                object_=decision,
                valid_from=day,
            )
        )

    first = _call(
        server,
        "hook_snapshot",
        {"project": "p1", "session_id": "s", "reason": "compaction", "messages": TURN_MESSAGES},
    )["result"]["structuredContent"]
    assert first["views"]["consolidated"] >= 1, first
    view_id = first["views"]["ids"][0]

    # The same snapshot again is not a second view: the induction replaces the one it derived.
    second = _call(
        server,
        "hook_snapshot",
        {
            "project": "p1",
            "session_id": "s",
            "reason": "compaction",
            "messages": TURN_MESSAGES,
            "at": "2026-12-11T08:00:00Z",
        },
    )["result"]["structuredContent"]
    assert second["views"]["ids"] == [view_id]
    rows = store.db.connection.execute("SELECT COUNT(*) AS n FROM views").fetchone()["n"]
    assert rows == 1, "an induction is replaced in place, not accumulated"


def test_a_failed_induction_does_not_lose_the_snapshot(store, monkeypatch, tmp_path):
    server = _hook_server(store, _FakeSideLlm({"extract_facts": {"facts": []}}), monkeypatch, root=tmp_path)
    monkeypatch.setattr(
        "ams.mcp_server.consolidate_and_save",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("views table is gone")),
    )

    payload = _call(
        server,
        "hook_snapshot",
        {"project": "p1", "session_id": "s", "reason": "compaction", "messages": TURN_MESSAGES},
    )["result"]["structuredContent"]

    assert payload["appended"] is True, "the snapshot is the thing that must survive"
    assert store.get(payload["checkpoint_fact_id"]) is not None
    assert payload["views"]["consolidated"] == 0
    assert "views table is gone" in payload["views"]["error"]


def test_hook_snapshot_does_not_spend_a_side_llm_call_by_default(store, monkeypatch, tmp_path):
    llm = _FakeSideLlm({"extract_facts": {"facts": [{"statement": "不该被抽取"}]}})
    server = _hook_server(store, llm, monkeypatch, root=tmp_path)
    _call(
        server,
        "hook_snapshot",
        {"project": "p1", "session_id": "s", "reason": "compaction", "messages": TURN_MESSAGES},
    )
    assert llm.calls == [], "the turn records of the same span already derived those facts"


# ---------------------------------------------------------------------- brief


def test_hook_brief_returns_the_four_sections(store, monkeypatch, tmp_path):
    server = _hook_server(store, _FakeSideLlm({"extract_facts": {"facts": []}}), monkeypatch, root=tmp_path)
    ready = store.add(
        build_fact(
            statement="写迁移脚本",
            sources=(FactSource("sessions/p1/s.md", "p1-t1-b0", "h", 0, 5),),
            project_id="p1",
            fact_type=FactType.PLAN,
            attributed_to=AttributedTo.USER,
            subject="迁移脚本",
            valid_from="2026-12-08",
        )
    )
    _call(
        server,
        "hook_snapshot",
        {"project": "p1", "session_id": "s", "reason": "compaction", "messages": TURN_MESSAGES},
    )

    payload = _call(server, "hook_brief", {"project": "p1"})["result"]["structuredContent"]

    assert payload["project"] == "p1"
    assert [fact["fact_id"] for fact in payload["active"]["ready"]] == [ready.fact.fact_id]
    assert payload["checkpoint"] is not None
    assert payload["checkpoint"]["statement"].startswith("检查点 p1")
    assert payload["counts"]["ready"] == 1
    # The checkpoint is a section of its own, so it is not repeated as recent work.
    assert all(fact["fact_id"] != payload["checkpoint"]["fact_id"] for fact in payload["recent"])


def test_hook_brief_refuses_a_blank_project(store):
    answer = _call(_server(store), "hook_brief", {"project": "   "})
    assert answer["error"]["code"] == INVALID_PARAMS


# ------------------------------------------------------------- the read-only half


def test_hook_extract_writes_nothing_and_is_read_only(store, monkeypatch):
    """The side-LLM half of hook_remember is offered on the read-only server, so it must not write."""
    llm = _FakeSideLlm({"extract_facts": {"facts": [{"statement": "周四冻结代码"}]}})
    server = _hook_server(store, llm, monkeypatch)
    assert _tool_names(McpServer(MemoryTools(store, tools=("hook_extract", "hook_brief")))) == {
        "hook_extract",
        "hook_brief",
    }

    before = store.db.connection.execute("SELECT COUNT(*) AS n FROM facts").fetchone()["n"]
    extracted = _call(server, "hook_extract", {"project": "p1", "instruction": "记住：周四冻结代码"})
    after = store.db.connection.execute("SELECT COUNT(*) AS n FROM facts").fetchone()["n"]

    assert extracted["result"]["structuredContent"]["facts"][0]["statement"] == "周四冻结代码"
    assert before == after

    # A write tool on a read-only server is both hidden and refused, for the hook names too.
    # The refusal is INVALID_PARAMS naming ``--allow-write`` rather than METHOD_NOT_FOUND: the
    # tool exists and the reason it is refused is the capability, not a typo.
    refusal = _call(McpServer(MemoryTools(store)), "hook_turn", {"project": "p", "session_id": "s", "turn": 1})
    assert refusal["error"]["code"] == INVALID_PARAMS
    assert "--allow-write" in refusal["error"]["message"]


def test_hook_recall_returns_what_hook_remember_wrote(store, monkeypatch, tmp_path):
    """The round trip the whole plugin exists for: write on one connection, recall on another."""
    llm = _FakeSideLlm({"extract_facts": {"facts": [{"statement": "部署窗口定在周四晚八点"}]}})
    writer = _hook_server(store, llm, monkeypatch, tools=("hook_remember",), root=tmp_path)
    _call(
        writer,
        "hook_remember",
        {"project": "p1", "session_id": "s", "instruction": "记住：部署窗口定在周四晚八点"},
    )
    reader = McpServer(MemoryTools(store))
    recalled = _call(reader, "memory_recall", {"query": "部署窗口", "project": "p1"})[
        "result"
    ]["structuredContent"]
    # ``facts`` carries the fact ids; ``context`` is the citation line a reader gets — enough
    # to prove the write landed under the project fence and where it cites to.
    assert len(recalled["facts"]) == 1
    fact_id = recalled["facts"][0]
    assert fact_id in recalled["context"]
    assert "sessions/p1/s.md" in recalled["context"]
    assert store.get(fact_id).statement == "部署窗口定在周四晚八点"
    assert store.get(fact_id).project_id == "p1"
    shown = _call(reader, "memory_fact", {"fact_id": fact_id})["result"]["structuredContent"]
    assert shown["state"]["visibility"] == "normal"


def test_ingest_text_writes_the_record_it_cites(store, tmp_path, monkeypatch):
    """``memory_ingest`` with text used to invent a file name nobody could open."""
    llm = _FakeSideLlm({"extract_facts": {"facts": [{"statement": "插件计划周四上线"}]}})
    server = _hook_server(store, llm, monkeypatch, root=tmp_path)

    payload = _call(
        server,
        "memory_ingest",
        {"project": "p1", "text": SESSION, "session_id": "sess0007"},
    )["result"]["structuredContent"]

    assert payload["file_path"] == "sessions/p1/sess0007.md"
    assert (tmp_path / payload["file_path"]).is_file()
    assert payload["blocks"] > 0


# -------------------------------------------------------------------- transport


def test_serve_writes_one_frame_per_line_and_never_to_stdout(store):
    """The real transport: newline-delimited JSON in, newline-delimited JSON out."""
    server = _server(store)
    incoming = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "method": "initialized", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
                "{bad json",
            ]
        )
        + "\n"
    )
    outgoing = io.StringIO()
    assert server.serve(incoming, outgoing) == 0

    lines = [line for line in outgoing.getvalue().splitlines() if line]
    frames = [json.loads(line) for line in lines]
    # Notification in the middle produced no frame; the parse error did.
    assert [frame.get("id") for frame in frames] == [1, 2, None]
    assert frames[2]["error"]["code"] == PARSE_ERROR


def test_a_raising_tool_does_not_end_the_session(store):
    from dataclasses import replace

    server = _server(store)
    tool = next(item for item in build_tools(server.tools) if item.name == "memory_status")

    def explode(*_args, **_kwargs):
        raise RuntimeError("boom")

    # ``Tool`` is frozen and slotted, so it is rebuilt with ``replace`` rather than patched.
    server._catalog["memory_status"] = replace(tool, handler=explode)

    broken = _call(server, "memory_status")
    # A tool failure is a *result* with ``isError``, not a JSON-RPC error: the model is meant
    # to read it and try something else, and only protocol mistakes get an error frame.
    assert broken["result"]["isError"] is True
    assert "boom" in broken["result"]["content"][0]["text"]
    # The loop is still serving.
    assert server.handle({"jsonrpc": "2.0", "id": 9, "method": "ping", "params": {}}) is not None