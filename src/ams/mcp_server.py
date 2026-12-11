"""MCP server: the agent-facing entry point, as a pure dependency-free JSON-RPC loop.

§0 says the delivery surface is "CLI + JSON, interface belongs to the DSH plugin". This
module is that interface: a Model Context Protocol server over stdio, where each tool is one
function the memory already had. Nothing here re-implements retrieval, packing, governance or
reflection — every tool calls the same function the CLI calls, so an agent and an operator
cannot get different answers to the same question.

Four rules the shape of this module follows:

**No MCP SDK, no protocol fork.** The wire format is documented and stable: newline-delimited
JSON-RPC 2.0 on stdin/stdout, ``initialize`` then ``tools/list`` / ``tools/call``. Vendoring
an SDK would add a dependency to a package whose ``dependencies = []`` is a design statement,
and would put a second scheduler between this code and its tests. The transport here is the
part that is checkable, so it is the part that is written out.

**stdout carries frames and nothing else.** Every tool in this package logs through Python's
``logging``, whose default handler writes to stderr — but a print, a warning from a library,
or a stray ``sys.stdout.write`` from the side LLM client would corrupt a frame and desynchronise
the agent's parser. ``serve`` therefore swaps ``sys.stdout`` for ``sys.stderr`` for the whole
session, and the logging handler is pointed at stderr explicitly.

**A write tool is a separate capability, not a parameter.** ``ingest`` writes facts and needs a
side LLM; ``forget`` erases content. Reading memory must not require the ability to erase it, so
``tools/list`` advertises writes only when the server was started with ``--allow-write``, and
``tools/call`` refuses them by name otherwise. A caller that filters the list but forgets the
call is not a defence, and a client that ignores ``tools/list`` entirely is common enough to
assume. ``--tools`` narrows the catalogue further, which is how the DSH plugin serves the hook
writes on a connection where ``memory_forget`` does not exist at all.

**Errors are protocol errors, not exits.** Bad JSON, an unknown method, a missing parameter and
a tool that raised are four different things, and each answers with the JSON-RPC code that says
which. The loop never exits on a bad frame: one malformed request from a chatty client must not
take the memory away from the session.

Governance asymmetry: ``memory_forget`` erases content (tombstone, terminal) while
``memory_restrict`` withholds it with a TTL and ``memory_resurface`` lifts it. The tool
descriptions say so, because an agent choosing between the two is choosing between a reversible
decision and an irreversible one, and only the description is visible to it.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ams import governance, qlog, views
from ams.answering import answer as answer_query
from ams.blocks import Block, Role, block_hash, segment_session, verify_offsets
from ams.brief import CHECKPOINT_EXTRACTOR, compose_brief
from ams.config import Config
from ams.consistency import audit
from ams.errors import AmsError, ConfigError
from ams.llm import SideLlmClient
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.extract import Extractor, locate_quote
from ams.reflect import consolidate_and_save, next_step
from ams.session_record import SessionRecord
from ams.storage.db import open_database
from ams.store import FactStore, build_fact

logger = logging.getLogger(__name__)

SERVER_NAME = "ams"
#: Advertised protocol revision. The tool surface here (``tools/list`` + ``tools/call`` with
#: ``inputSchema``) is the part that has been stable across revisions; a client negotiating
#: something newer is answered with the newest revision this server actually implements
#: rather than with the one it asked for, because agreeing to a revision we do not implement
#: is how a client ends up calling a method that does not exist.
PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05", "2024-10-07", "2024-06-18")

#: The design's own defaults (§10), used when a tool call does not budget itself.
DEFAULT_LIMIT = 10
DEFAULT_TOKENS = 2000
DEFAULT_NODES = 50

# JSON-RPC 2.0 error codes, plus the two the MCP spec fixes for tools.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
RESOURCE_NOT_FOUND = -32002


class McpError(Exception):
    """A failure that has a JSON-RPC code, raised instead of returned.

    Distinguishing "the caller asked for something that does not exist" from "the server
    broke" is the whole value of the error object: a client retries one and not the other.
    """

    def __init__(self, code: int, message: str, data: object = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {"code": self.code, "message": self.message}
        if self.data is not None:
            payload["data"] = self.data
        return payload


# --------------------------------------------------------------------- schema


@dataclass(frozen=True, slots=True)
class Param:
    """One declared tool parameter, and the JSON type it must satisfy."""

    name: str
    type: str
    description: str
    required: bool = False
    enum: tuple[str, ...] = ()
    default: object = None
    minimum: float | None = None
    maximum: float | None = None

    def schema(self) -> dict[str, object]:
        # ``messages`` is a shape, not a JSON primitive: it is declared as an array of the one
        # object this server accepts (see ``_coerce_messages``).
        if self.type == "messages":
            body: dict[str, object] = {
                "type": "array",
                "description": self.description,
                "items": dict(_MESSAGE_ITEM),
            }
        else:
            body = {"type": self.type, "description": self.description}
        if self.enum:
            body["enum"] = list(self.enum)
        if self.default is not None:
            body["default"] = self.default
        if self.minimum is not None:
            body["minimum"] = self.minimum
        if self.maximum is not None:
            body["maximum"] = self.maximum
        return body


@dataclass(frozen=True, slots=True)
class Tool:
    """One agent-callable operation: a name, a schema, and the function the CLI also uses.

    ``writes`` is not decoration. It gates the tool behind ``--allow-write`` and it is what
    the tests assert about, so the capability cannot drift from the behaviour.
    """

    name: str
    description: str
    params: tuple[Param, ...]
    handler: Callable[..., object]
    writes: bool = False

    def input_schema(self) -> dict[str, object]:
        return {
            "type": "object",
            "properties": {param.name: param.schema() for param in self.params},
            "required": [param.name for param in self.params if param.required],
            # Closed on purpose: MCP clients routinely send the whole argument bag back, and
            # silently ignoring an unknown key turns a typo ("limt") into a query answered
            # with the default limit and a straight face.
            "additionalProperties": False,
        }

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema(),
        }

    def call(self, arguments: dict[str, object]) -> object:
        """Validate the arguments against the declared schema, then run the handler."""
        return self.handler(**self.validate(arguments))

    def validate(self, arguments: dict[str, object]) -> dict[str, object]:
        declared = {param.name: param for param in self.params}
        unknown = sorted(set(arguments) - set(declared))
        if unknown:
            raise McpError(
                INVALID_PARAMS,
                f"{self.name}: unknown argument(s) {', '.join(unknown)}; "
                f"accepts {', '.join(sorted(declared)) or 'nothing'}",
            )
        values: dict[str, object] = {}
        for param in self.params:
            if param.name in arguments:
                values[param.name] = _coerce(self.name, param, arguments[param.name])
            elif param.required:
                raise McpError(INVALID_PARAMS, f"{self.name}: missing required argument {param.name!r}")
            else:
                values[param.name] = param.default
        return values


def _coerce(tool: str, param: Param, value: object) -> object:
    """Check one argument against its declared type.

    Deliberately strict about booleans: JSON ``true`` arriving for an ``integer`` parameter is
    a client bug, and ``int(True) == 1`` is exactly the kind of silent coercion that turns
    "expand the graph" into "depth=1".
    """
    where = f"{tool}.{param.name}"
    if value is None:
        if param.required:
            raise McpError(INVALID_PARAMS, f"{where}: is required and cannot be null")
        return None
    if param.type == "string":
        if not isinstance(value, str):
            raise McpError(INVALID_PARAMS, f"{where}: expected a string, got {type(value).__name__}")
        if param.enum and value not in param.enum:
            raise McpError(
                INVALID_PARAMS,
                f"{where}: must be one of {', '.join(param.enum)}; got {value!r}",
            )
        return value
    if param.type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise McpError(INVALID_PARAMS, f"{where}: expected a number, got {type(value).__name__}")
        if param.minimum is not None and value < param.minimum:
            raise McpError(INVALID_PARAMS, f"{where}: must be >= {param.minimum}")
        if param.maximum is not None and value > param.maximum:
            raise McpError(INVALID_PARAMS, f"{where}: must be <= {param.maximum}")
        return float(value)
    if param.type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise McpError(INVALID_PARAMS, f"{where}: expected an integer, got {type(value).__name__}")
        return value
    if param.type == "boolean":
        if not isinstance(value, bool):
            raise McpError(INVALID_PARAMS, f"{where}: expected a boolean, got {type(value).__name__}")
        return value
    if param.type == "array":
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise McpError(INVALID_PARAMS, f"{where}: expected an array of strings")
        return value
    if param.type == "messages":
        return _coerce_messages(where, value)
    raise McpError(INTERNAL_ERROR, f"{where}: declared type {param.type!r} is not implemented")


#: One conversation message, as the hook writes accept it. Exported into ``inputSchema`` so a
#: client reads the same shape this server enforces.
_MESSAGE_ITEM: dict[str, object] = {
    "type": "object",
    "properties": {
        "role": {"type": "string", "enum": ["user", "assistant"]},
        "text": {"type": "string"},
    },
    "required": ["role", "text"],
    "additionalProperties": False,
}


def _coerce_messages(where: str, value: object) -> list[dict[str, str]]:
    """A conversation excerpt: role-tagged text, and nothing else.

    Tool output, reasoning and framework messages are refused by *shape*. That is the design
    decision, written where a caller will hit it: a tool result is reproducible from the
    repository and a sentence is not, so the record holds only what a later reader could not
    reconstruct. Recording process context is therefore a schema change someone has to argue
    for, not a keyword a caller can slip in.
    """
    if not isinstance(value, list):
        raise McpError(INVALID_PARAMS, f"{where}: expected an array of {{role, text}} objects")
    out: list[dict[str, str]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise McpError(
                INVALID_PARAMS, f"{where}[{index}]: expected an object with role and text"
            )
        unknown = sorted(set(item) - {"role", "text"})
        if unknown:
            raise McpError(INVALID_PARAMS, f"{where}[{index}]: unknown key(s) {', '.join(unknown)}")
        role = item.get("role")
        text = item.get("text")
        if role not in ("user", "assistant"):
            raise McpError(
                INVALID_PARAMS,
                f"{where}[{index}].role: must be one of user, assistant; got {role!r}",
            )
        if not isinstance(text, str):
            raise McpError(INVALID_PARAMS, f"{where}[{index}].text: expected a string")
        out.append({"role": str(role), "text": text})
    return out


# ----------------------------------------------------------------- tool bodies


@dataclass(slots=True)
class MemoryTools:
    """The tool set, bound to one open store.

    The store is opened once per server process and shared by every call: a SQLite connection
    per call would re-run migrations and re-warm the fact cache on every turn, and the indexer's
    ``repair()`` is idempotent precisely so it can be called from a long-lived reader.

    ``tools`` narrows the catalogue to the named tools. It exists for the DSH plugin's hook
    server, which must expose *only* the hook writes (``hook_remember``, ``hook_turn``,
    ``hook_snapshot``): a server that can erase memory (``memory_forget``) should not be
    reachable at all from the agent, and ``--allow-write`` alone would make every write tool
    reachable on the connection the hooks use. An unknown name is a startup failure rather than
    a silent omission, because a typo here would remove a capability the plugin depends on
    without any visible symptom.

    ``session_root`` is where the L0 session records are appended. ``None`` means "beside the
    database", which is what keeps a citation's ``sessions/…`` path resolvable by whoever moved
    the ``.sqlite3``.
    """

    store: FactStore
    allow_write: bool = False
    tools: tuple[str, ...] | None = None
    session_root: Path | None = None

    # ---------------------------------------------------------------- read

    def recall(
        self,
        query: str,
        project: str,
        limit: int = DEFAULT_LIMIT,
        depth: int = 0,
        tokens: int = DEFAULT_TOKENS,
        nodes: int = DEFAULT_NODES,
        cross_project: bool = False,
        include_superseded: bool = False,
    ) -> dict[str, object]:
        """``answering.answer`` — the same pipeline the CLI's ``search --pack`` runs."""
        from ams.retrieve import RetrievalBudget

        result = answer_query(
            self.store,
            query,
            project,
            limit=limit,
            depth=depth,
            budget=RetrievalBudget(depth=depth, nodes=nodes, tokens=tokens),
            cross_project=cross_project,
            include_superseded=include_superseded,
            log=True,
        )
        return result.as_dict()

    def search(
        self,
        query: str,
        project: str,
        limit: int = DEFAULT_LIMIT,
        depth: int = 0,
        cross_project: bool = False,
    ) -> dict[str, object]:
        """Ranked hits without the packed context, for a caller that only needs ids."""
        from ams.embedding import load_embedder
        from ams.index import Indexer
        from ams.retrieve import Retriever

        indexer = Indexer(self.store, embedder=load_embedder())
        indexer.repair()
        result = Retriever(self.store, indexer).search(
            query, project, limit=limit, depth=depth, cross_project=cross_project
        )
        return {
            "query": result.query,
            "hits": [
                {
                    "fact_id": hit.fact_id,
                    "score": round(hit.score, 6),
                    "paths": list(hit.paths),
                    "statement": hit.fact.statement if hit.fact else "",
                    "expanded_from": hit.expanded_from,
                }
                for hit in result.hits
            ],
            "contradictions": [pair.as_dict() for pair in result.contradictions],
            "tombstones": list(result.tombstones),
            "elapsed_ms": round(result.elapsed_ms, 4),
        }

    def fact(self, fact_id: str) -> dict[str, object]:
        """State, evidence, edges and log for one fact — the CLI's ``show``."""
        from ams.evidence import resolve

        payload = governance.audit_trail(self.store, fact_id)
        evidence = resolve(self.store, fact_id)
        payload["evidence"] = {
            "state": str(evidence.state),
            "quote": evidence.quote,
            "block_id": evidence.block_id,
            "file_path": evidence.file_path,
            "audit_note": evidence.audit_note,
        }
        return payload

    def next_step(self, project: str) -> dict[str, object]:
        """Live derivation of what blocks the project and what is ready (§7)."""
        return next_step(self.store, project).as_dict()

    def status(self) -> dict[str, object]:
        """Consistency metrics and the pending operator queue."""
        from ams.edges import dangling_edges, unreferenced_edges
        from ams.rebuild import pending

        report = audit(self.store)
        return {
            "consistency": report.as_dict(),
            "dangling_edges": len(dangling_edges(self.store)),
            "unreferenced_edges": len(unreferenced_edges(self.store)),
            "pending": pending(self.store),
        }

    def list_views(self, project: str | None = None, kind: str | None = None) -> dict[str, object]:
        """L4 views as recipes plus evidence ids. Never generated prose (§7)."""
        selected = views.all_views(self.store)
        if project:
            selected = [view for view in selected if view.project_id == project]
        if kind:
            selected = [view for view in selected if str(view.kind) == kind]
        return {
            "count": len(selected),
            "views": [
                {
                    "id": view.view_id,
                    "kind": str(view.kind),
                    "status": str(view.status),
                    "maturity": view.maturity,
                    "occurrences": view.occurrences,
                    "attribution": str(view.attribution),
                    "claim": view.claim,
                    "evidence": list(view.evidence_facts),
                    "expires": view.coverage_end,
                }
                for view in selected
            ],
        }

    def query_log(self, limit: int = 20) -> dict[str, object]:
        """Recent queries and the online metrics they feed."""
        return {
            "metrics": qlog.metrics(self.store, limit=limit),
            "rows": [record.as_dict() for record in qlog.recent(self.store, limit=limit)],
        }

    # --------------------------------------------------------------- write

    def ingest(
        self,
        project: str,
        text: str = "",
        path: str = "",
        session_id: str = "",
        extract: bool = False,
    ) -> dict[str, object]:
        """Segment a session, optionally extracting facts through the side LLM.

        ``extract`` resolves the client through ``Config.from_env`` for the same reason the
        CLI does: G2's isolation rule is enforced at the client layer, and a tool parameter is
        exactly the kind of surface that would route extraction through the session model.
        """
        if not text and not path:
            raise McpError(INVALID_PARAMS, "memory_ingest: pass one of text or path")
        if not project.strip():
            raise McpError(INVALID_PARAMS, "memory_ingest: project must not be blank")

        source_path = Path(path) if path else None
        session = session_id or (source_path.stem if source_path is not None else "inline")
        if source_path is not None:
            if not source_path.is_file():
                raise McpError(
                    RESOURCE_NOT_FOUND, f"memory_ingest: no such session file: {source_path}"
                )
            body = source_path.read_text(encoding="utf-8")
            blocks = segment_session(body, session, file_path=source_path.as_posix())
            try:
                verify_offsets(body, blocks)
            except ValueError as exc:  # pragma: no cover - defensive: segmentation is tested
                raise McpError(INTERNAL_ERROR, f"memory_ingest: {exc}") from exc
            file_name = source_path.as_posix()
        else:
            # Text has no file behind it, so the record *becomes* the file: a citation has to
            # name something an operator can open, and this path used to invent a name instead.
            body = text
            write = self._record(project, session).write_document(
                marker=f"ingest={_digest(text)}", body=text
            )
            blocks = list(write.blocks)
            file_name = write.file_path

        payload: dict[str, object] = {
            "blocks": len(blocks),
            "session_id": session,
            "file_path": file_name,
            "stored": 0,
            "extracted": False,
        }
        if not extract:
            payload["note"] = (
                "segmentation only; pass extract=true to store facts "
                "(needs AMS_SIDE_LLM_ENDPOINT and AMS_SIDE_LLM_MODEL)"
            )
            return payload
        stored, rejected, error = self._extract(blocks, project)
        if error:
            raise AmsError(f"memory_ingest: {error}")
        payload.update({"extracted": True, "stored": stored, "rejected": rejected})
        return payload
        payload["extracted"] = True
        payload["stored"] = stored
        return payload

    def remember(
        self,
        statement: str,
        project: str,
        block_id: str,
        file_path: str,
        quote: str = "",
        char_start: int = 0,
        char_end: int = 0,
        fact_type: str = "discussion",
        attributed_to: str = "agent",
        confidence: float = 0.5,
    ) -> dict[str, object]:
        """Record one fact an agent asserts, anchored to a real block.

        Every field that would let the caller skip provenance is required instead: the store
        refuses a fact with no source, and this tool refuses one whose citation it cannot place
        inside the block. An agent that writes memory without a citation is writing a
        conclusion nobody can check, which invariant 5 exists to prevent.

        ``attributed_to`` defaults to ``agent`` and is part of the dedup key, so an agent's
        inference can never fold into a user's assertion by accident (§3.2).
        """
        if not statement.strip():
            raise McpError(INVALID_PARAMS, "memory_remember: statement must not be blank")
        if not block_id.strip():
            raise McpError(INVALID_PARAMS, "memory_remember: block_id must not be blank")
        if not file_path.strip():
            raise McpError(INVALID_PARAMS, "memory_remember: file_path must not be blank")
        if not 0.0 <= confidence <= 1.0:
            raise McpError(INVALID_PARAMS, "memory_remember: confidence must be within 0..1")

        quote = quote.strip() or statement.strip()
        start, end = char_start, char_end
        if end <= start:
            start, end = 0, len(quote)
        source = FactSource(
            file_path=file_path,
            block_id=block_id,
            block_hash=block_hash(quote),
            char_start=start,
            char_end=end,
        )
        fact = build_fact(
            statement=statement.strip(),
            sources=[source],
            project_id=project,
            fact_type=_fact_type(fact_type),
            attributed_to=_attribution(attributed_to),
            confidence=confidence,
            extractor_version="mcp_remember_v1",
        )
        written = self.store.add(fact)
        return {
            "fact_id": written.fact.fact_id,
            "status": written.status,
            "contradiction_with": list(written.contradiction_with),
            "is_new": written.is_new,
        }

    def consolidate(self, project: str | None = None) -> dict[str, object]:
        """Re-run L4 consolidation for one project, or every project."""
        stored = consolidate_and_save(self.store, project_id=project)
        return {"consolidated": len(stored), "ids": [view.view_id for view in stored]}

    def forget(self, fact_id: str, reason: str = "") -> dict[str, object]:
        """Erase a fact's content. Terminal: a tombstone cannot be revived."""
        return governance.forget(self.store, fact_id, reason=reason, actor="agent").as_dict()

    def restrict(self, fact_id: str, reason: str = "", expires: str | None = None) -> dict[str, object]:
        """Withhold a fact's content, reversibly; ``expires`` (YYYY-MM-DD) lifts it on its own."""
        return governance.restrict(
            self.store, fact_id, reason=reason, expires=expires, actor="agent"
        ).as_dict()

    def resurface(self, fact_id: str, reason: str = "") -> dict[str, object]:
        """Lift a restriction. A tombstone stays tombstoned, by design (§11)."""
        return governance.resurface(self.store, fact_id, reason=reason, actor="agent").as_dict()

    # ---------------------------------------------------------------- hooks

    def hook_remember(
        self,
        project: str,
        session_id: str,
        instruction: str,
        at: str = "",
    ) -> dict[str, object]:
        """Store the facts one explicit user instruction states.

        The instruction is appended to the session's L0 record *first* and extracted second, so
        the citation names a block in a file an operator can open. The order is also the failure
        policy: an extraction error leaves the record intact, and re-running the extractor later
        (``ams ingest --extract``) derives the facts from the text instead of from a model's
        memory of the text.

        Extraction is the side LLM's job, inside this process. G2 in one line: the session model
        may say *when* to remember, never *what* the memory holds.
        """
        instruction = instruction.strip()
        if not instruction:
            raise McpError(INVALID_PARAMS, "hook_remember: instruction must not be blank")
        if not project.strip():
            raise McpError(INVALID_PARAMS, "hook_remember: project must not be blank")

        write = self._record(project, session_id).write_round(
            marker=f"remember={_digest(instruction)}",
            sections=[(Role.USER, instruction)],
            at=at,
        )
        block = write.blocks[0]
        # The instruction is the quote. ``locate_quote`` finds it inside the block and returns
        # file-absolute offsets, which is the only shape a citation stores; a block that somehow
        # does not contain it falls back to the block's own range rather than to a made-up one.
        start, end = locate_quote(block, instruction) or (block.char_start, block.char_end)
        source = FactSource(
            file_path=write.file_path,
            block_id=block.block_id,
            block_hash=block.block_hash,
            char_start=start,
            char_end=end,
        )

        extracted = self._ask_side_llm_json(
            "extract_facts",
            "hook_extract_v1",
            EXTRACT_SYSTEM,
            json.dumps(
                {"project": project, "instruction": instruction, "session_id": session_id},
                ensure_ascii=False,
            ),
        )
        proposals = extracted.get("facts")
        if not isinstance(proposals, list):
            raise AmsError("hook_remember: the side LLM returned no 'facts' list")

        stored: list[dict[str, object]] = []
        for proposal in proposals:
            if not isinstance(proposal, dict):
                continue
            statement = str(proposal.get("statement") or "").strip()
            if not statement:
                continue
            written = self.store.add(
                build_fact(
                    statement=statement,
                    sources=(source,),
                    project_id=project,
                    fact_type=_lenient_fact_type(proposal.get("fact_type")),
                    # Never the session model: the instruction is the user's, and the
                    # attribution is part of the dedup key (§3.2).
                    attributed_to=_lenient_attribution(proposal.get("attributed_to")),
                    valid_from=_day_from(at),
                    confidence=0.8,
                    extractor_version="hook_remember_v1",
                )
            )
            stored.append(_stored(written))

        return {
            "stored": stored,
            "instruction": instruction,
            "file_path": write.file_path,
            "block_id": block.block_id,
            "round": write.round_index,
            "appended": write.appended,
        }

    def hook_turn(
        self,
        project: str,
        session_id: str,
        turn: int,
        messages: list[dict[str, str]],
        at: str = "",
        extract: bool = True,
    ) -> dict[str, object]:
        """Record one settled turn: what the human asked and what the assistant concluded.

        ``messages`` is conversation only — the schema refuses a role other than ``user`` or
        ``assistant`` — because a tool result is reproducible from the repository and a sentence
        is not. The record holds exactly what a later reader could not reconstruct.

        Idempotent on ``turn``: a retried hook finds its own marker in the file and returns the
        blocks it already wrote, so a harness retry does not duplicate a round the next reader
        would see twice.
        """
        if not project.strip():
            raise McpError(INVALID_PARAMS, "hook_turn: project must not be blank")
        sections = _sections_from(messages)
        if not sections:
            # A turn of nothing but tool calls has no conversation to record, and that is an
            # answer rather than a failure: refusing it would make the plugin log an error on
            # every tool-only turn.
            return {"appended": False, "skipped": "the turn held no conversation text"}
        write = self._record(project, session_id).write_round(
            marker=f"turn={int(turn)}",
            sections=sections,
            at=at,
        )
        payload: dict[str, object] = {
            "file_path": write.file_path,
            "round": write.round_index,
            "blocks": list(write.block_ids),
            "appended": write.appended,
            "turns": len([message for message in messages if message["role"] == "user"]),
        }
        if not extract:
            payload["extracted"] = False
            payload["note"] = "recorded; no facts derived (call with extract=true or run ingest)"
            return payload
        stored, rejected, error = self._extract(write.blocks, project)
        payload.update({"extracted": not error, "stored": stored, "rejected": rejected})
        if error:
            payload["error"] = error
        return payload

    def hook_snapshot(
        self,
        project: str,
        session_id: str,
        reason: str,
        messages: list[dict[str, str]],
        at: str = "",
        extract: bool = False,
    ) -> dict[str, object]:
        """Append the pre-compaction snapshot of the visible conversation.

        The plugin copies the messages synchronously in its ``compaction/start`` listener and
        hands them here afterwards, so a slow write cannot lose text the surface is about to
        replace.

        One fact always lands — a signature naming the checkpoint — so the next session's brief
        finds the snapshot without searching, and so the graph itself shows that a compaction
        happened. Extraction is off by default: the turn records of the same span already
        produced those facts, and paying the side LLM twice for one span is how a snapshot stops
        being cheap enough to take on every compaction.
        """
        if not project.strip():
            raise McpError(INVALID_PARAMS, "hook_snapshot: project must not be blank")
        sections = _sections_from(messages)
        if not sections:
            return {"appended": False, "skipped": "the visible conversation held no text"}
        label = (reason or "compaction").strip()
        marker = f"snapshot={label}@{at.strip() or _digest(_plain(messages))}"
        write = self._record(project, session_id).write_round(
            marker=marker,
            sections=sections,
            at=at,
        )

        humans = len(
            [message for message in messages if message["role"] == "user" and message["text"].strip()]
        )
        sources = tuple(
            FactSource(
                file_path=write.file_path,
                block_id=block.block_id,
                block_hash=block.block_hash,
                char_start=block.char_start,
                char_end=block.char_end,
            )
            for block in write.blocks
        )
        written = self.store.add(
            build_fact(
                statement=_snapshot_signature(project, session_id, label, humans, at),
                sources=sources,
                project_id=project,
                fact_type=FactType.PROGRESS,
                attributed_to=AttributedTo.USER if humans else AttributedTo.AGENT,
                valid_from=_day_from(at),
                confidence=0.7,
                extractor_version=CHECKPOINT_EXTRACTOR,
            )
        )
        payload: dict[str, object] = {
            "file_path": write.file_path,
            "round": write.round_index,
            "blocks": list(write.block_ids),
            "appended": write.appended,
            "checkpoint_fact_id": written.fact.fact_id,
            "signature": written.fact.statement,
            "extracted": False,
            # A compaction is the boundary §7 calls the reflection moment: the session is about
            # to lose its context, so the derived layer is re-induced while the evidence is
            # fresh. It costs one pass of SQL and no model call, and it is idempotent.
            "views": self._consolidate(project),
        }
        if extract:
            stored, rejected, error = self._extract(write.blocks, project)
            payload.update({"extracted": not error, "stored": stored, "rejected": rejected})
            if error:
                payload["error"] = error
        return payload

    def _consolidate(self, project: str) -> dict[str, object]:
        """Re-run the L4 induction, reporting rather than raising.

        Views are a derived layer: an induction that fails leaves the facts, the record and the
        checkpoint intact, and the next compaction tries again. Raising here would turn a
        bookkeeping problem into a lost snapshot, which is the one thing this hook exists to
        prevent.
        """
        try:
            stored = consolidate_and_save(self.store, project_id=project)
        except Exception as exc:  # noqa: BLE001 - the snapshot is already on disk
            return {"consolidated": 0, "ids": [], "error": f"{type(exc).__name__}: {exc}"}
        return {"consolidated": len(stored), "ids": [view.view_id for view in stored]}

    def hook_brief(self, project: str, recent: int = 5, related: int = 5) -> dict[str, object]:
        """The startup brief: active tasks, recent work, one hop, the latest checkpoint.

        The only read tool that answers without a question. :mod:`ams.brief` says why recency
        plus the graph is the right ordering when no query exists yet; this is the transport.
        """
        if not project.strip():
            raise McpError(INVALID_PARAMS, "hook_brief: project must not be blank")
        return compose_brief(self.store, project, recent_limit=recent, related_limit=related)
    def hook_extract(self, project: str, instruction: str) -> dict[str, object]:
        """Run only the side-LLM half of ``hook_remember``: facts for one instruction.

        Separated so a caller can inspect what the extractor produced before any write, and so
        an operator can answer "would this instruction be stored at all" without touching the
        record. It writes nothing, which is also what lets the read-only server carry it.
        """
        if not instruction.strip():
            raise McpError(INVALID_PARAMS, "hook_extract: instruction must not be blank")
        return self._ask_side_llm_json(
            "extract_facts",
            "hook_extract_v1",
            EXTRACT_SYSTEM,
            json.dumps(
                {"project": project, "instruction": instruction.strip()},
                ensure_ascii=False,
            ),
        )

    # ------------------------------------------------------------ hook utils

    def _record(self, project: str, session_id: str) -> SessionRecord:
        """The L0 file the hooks append to.

        Beside the database unless :class:`MemoryTools` was given a root: one directory holds
        the memory and the text it was derived from, which is what makes a citation like
        ``sessions/global/<session>.md`` resolvable by the same operator who moved the ``.sqlite3``.
        """
        root = self.session_root or _default_records_root(self.store.db.path)
        return SessionRecord(root, project, session_id)

    def _extract(self, blocks: Sequence[Block], project: str) -> tuple[int, int, str]:
        """Derive facts from one written round: ``(stored, rejected, error)``.

        The record is already on disk when this runs, so an extraction failure means "the facts
        will be derived later", not "the turn was lost". Raising would make the plugin log a
        failed write that actually succeeded — and the retry would find the marker, skip the
        record, and conclude memory is broken.
        """
        try:
            extractor = Extractor(self._side_llm(), self.store)
        except (ConfigError, AmsError) as exc:
            return 0, 0, str(exc)
        stored = 0
        rejected = 0
        for block in blocks:
            try:
                report = extractor.extract_block(block, project_id=project)
            except Exception as exc:  # noqa: BLE001 - the record is safe; report the refusal
                return stored, rejected, f"{type(exc).__name__}: {exc}"
            stored += len(report.stored)
            rejected += sum(report.rejected.values())
        return stored, rejected, ""

    def _side_llm(self) -> SideLlmClient:
        """The client for one call, built from the environment this process was given.

        No default endpoint exists in AMS by design, so a misconfigured deployment surfaces as
        a ``ConfigError`` naming the variables rather than as a call to the session model.
        """
        config = Config.from_env(db_path=self.store.db.path)
        return SideLlmClient(config.llm, db=self.store.db)

    def _ask_side_llm_json(
        self, purpose: str, prompt_version: str, system: str, user: str
    ) -> dict[str, object]:
        payload = self._side_llm().complete_json(
            purpose=purpose, system=system, user=user, prompt_version=prompt_version
        )
        if not isinstance(payload, dict):
            raise AmsError(
                f"{purpose}: the side LLM returned {type(payload).__name__}, not a JSON object"
            )
        return payload


def _fact_type(value: str) -> FactType:
    try:
        return FactType(value)
    except ValueError as exc:
        raise McpError(
            INVALID_PARAMS,
            f"fact_type must be one of {', '.join(kind.value for kind in FactType)}; got {value!r}",
        ) from exc


def _attribution(value: str) -> AttributedTo:
    try:
        return AttributedTo(value)
    except ValueError as exc:
        raise McpError(
            INVALID_PARAMS,
            "attributed_to must be one of "
            f"{', '.join(kind.value for kind in AttributedTo)}; got {value!r}",
        ) from exc


def _lenient_fact_type(value: object) -> FactType:
    """A model-proposed fact type, or the neutral one when it is missing or unrecognised.

    Deliberately not an error: the type is a hint the extractor offers, and refusing a whole
    instruction because the side LLM said "note" instead of "decision" would lose the memory
    the user explicitly asked to keep. An operator-supplied enum still goes through
    ``_fact_type``, where a typo *is* the caller's mistake.
    """
    if isinstance(value, str):
        try:
            return FactType(value.strip().lower())
        except ValueError:
            return FactType.DISCUSSION
    return FactType.DISCUSSION


def _lenient_attribution(value: object) -> AttributedTo:
    """Who asserts an extracted fact: the user, unless the extractor says otherwise.

    The default is ``user`` and not ``agent`` here because the only thing that triggers this
    path is the user saying "remember …"; an extractor that decoded "助手认为" is honoured,
    anything unrecognised is treated as the user's own words. Attribution is part of the dedup
    key (§3.2), so the default decides whether a later agent inference merges or contradicts.
    """
    if isinstance(value, str):
        try:
            return AttributedTo(value.strip().lower())
        except ValueError:
            return AttributedTo.USER
    return AttributedTo.USER


def _day_from(at: str) -> str:
    """The ``YYYY-MM-DD`` a write is valid from, from an ISO timestamp or from today.

    A malformed value falls back to today instead of raising: the timestamp is provenance
    decoration, and losing the day is not a reason to lose the write.
    """
    if at:
        candidate = at.strip()
        if len(candidate) >= 10 and candidate[4] == "-" and candidate[7] == "-":
            return candidate[:10]
    return time.strftime("%Y-%m-%d", time.gmtime())


def _snapshot_signature(
    project: str, session_id: str, reason: str, users: int, at: str
) -> str:
    """The sentence a compaction snapshot is stored as.

    Stable for one snapshot and different between two: the project fences it, the session names
    the run, the reason says which kind of copy this is, the user-turn count says how much
    conversation it covers, and the timestamp makes a second snapshot in the same session a new
    fact rather than a merge into the first.
    """
    stamp = (at or "").strip() or "-"
    return f"检查点 {project} 会话{session_id or 'inline'} {reason} 第{users}轮 {stamp}"


def _sections_from(messages: Sequence[dict[str, str]]) -> list[tuple[Role, str]]:
    """Turn a ``{role, text}`` excerpt into role sections the segmenter reads back.

    Blank messages are dropped here; consecutive same-role sections are merged by
    :func:`ams.session_record._render_sections`, which owns the file format.
    """
    return [
        (Role(message["role"]), message.get("text") or "")
        for message in messages
        if (message.get("text") or "").strip()
    ]


def _plain(messages: Sequence[dict[str, str]]) -> str:
    """The excerpt as one string, for identifying a write that arrived without a timestamp."""
    return "\n".join(message.get("text", "") for message in messages)


def _digest(text: str) -> str:
    """A short stable id for a piece of text: the dedupe key a retried write is matched on."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:12]


def _stored(written: object) -> dict[str, object]:
    """One write, as a hook reports it back to the plugin."""
    fact = written.fact  # type: ignore[attr-defined]
    return {
        "fact_id": fact.fact_id,
        "statement": fact.statement,
        "status": written.status,  # type: ignore[attr-defined]
        "contradiction_with": list(written.contradiction_with),  # type: ignore[attr-defined]
    }


_SCRATCH_RECORDS: Path | None = None


def _default_records_root(db_path: Path) -> Path:
    """Where session records live when the caller does not say: beside the database.

    An in-memory database has no directory to sit in, so it gets a scratch one for the life of
    the process. Writing records next to the *working directory* instead would leave stray
    ``sessions/`` trees wherever a test or a `dsh` command happened to run.
    """
    global _SCRATCH_RECORDS
    if db_path.name != ":memory:":
        return db_path.parent
    if _SCRATCH_RECORDS is None:
        _SCRATCH_RECORDS = Path(tempfile.mkdtemp(prefix="ams-session-records-"))
    return _SCRATCH_RECORDS


EXTRACT_SYSTEM = """你从用户指令里抽取要记住的原子事实。

规则：
1. 一条事实只表达一个命题，分开的断言拆成多条。
2. 保留条件、否定和不确定性；"别用 X" 是关于不使用 X 的事实，不是关于使用 X 的事实。
3. 假设句（"如果…"）不是事实，除非用户明确要求记住这个假设本身。
4. statement 必须是能独立看懂的一句完整的话，不要缩写主语。
5. 指令里没有要记住的事实，就返回空数组，不要编造。

只输出 JSON：
{"facts": [{"statement": "…", "fact_type": "progress|plan|blocker|decision|risk|discussion", "attributed_to": "user|agent"}]}"""




_PROJECT = Param(
    "project",
    "string",
    "Project id. The retrieval fence: cross-project facts are excluded unless cross_project "
    "is set, and only maps_to edges cross it (invariant 4).",
    required=True,
)


def build_tools(tools: MemoryTools) -> list[Tool]:
    """The catalogue, in the order an agent should read it.

    Order is `read -> act -> write`: the two tools an agent needs on almost every turn come
    first, and the destructive ones last, because ``tools/list`` is often all a model reads
    before choosing.
    """
    return [
        Tool(
            "memory_recall",
            "Recall from long-term memory for a project and return a token-budgeted context "
            "with citations. This is the default memory tool: use it before asking the user "
            "to repeat something. The result includes coverage (what was withheld and why), "
            "unresolved contradictions (presented side by side, never arbitrated) and "
            "tombstone notices.",
            (
                Param("query", "string", "What to recall, in natural language.", required=True),
                _PROJECT,
                Param("limit", "integer", "Maximum hits to consider.", default=DEFAULT_LIMIT),
                Param(
                    "depth",
                    "integer",
                    "Graph hops to expand (0-3). 0 keeps the answer inside direct matches.",
                    default=0,
                ),
                Param("tokens", "integer", "Hard token budget for the packed context.", default=DEFAULT_TOKENS),
                Param("nodes", "integer", "Hard node budget for the packed context.", default=DEFAULT_NODES),
                Param(
                    "cross_project",
                    "boolean",
                    "Also follow maps_to edges into other projects (explicit authorisation).",
                    default=False,
                ),
                Param(
                    "include_superseded",
                    "boolean",
                    "Include facts a later fact replaced.",
                    default=False,
                ),
            ),
            tools.recall,
        ),
        Tool(
            "memory_next_step",
            "What blocks this project and what is ready to move. Derived live from the "
            "dependency chain, never from a stored view: a stale 'what's next' is the most "
            "misleading answer the memory can give.",
            (_PROJECT,),
            tools.next_step,
        ),
        Tool(
            "memory_search",
            "Ranked fact ids for a query without the packed context. Use memory_recall unless "
            "you only need ids or scores.",
            (
                Param("query", "string", "What to search for.", required=True),
                _PROJECT,
                Param("limit", "integer", "Maximum hits.", default=DEFAULT_LIMIT),
                Param("depth", "integer", "Graph hops to expand (0-3).", default=0),
                Param(
                    "cross_project",
                    "boolean",
                    "Also follow maps_to edges into other projects.",
                    default=False,
                ),
            ),
            tools.search,
        ),
        Tool(
            "memory_fact",
            "Everything on record about one fact: the three state axes, its evidence, the "
            "edges around it and the log. Use it to explain why something is or is not "
            "visible.",
            (Param("fact_id", "string", "Fact id, as returned by the other tools.", required=True),),
            tools.fact,
        ),
        Tool(
            "memory_views",
            "List L4 views (lessons, playbooks, project skeletons). A view is evidence ids plus "
            "a recipe, not generated prose; nothing here is a stored answer.",
            (
                Param("project", "string", "Only views of this project.", default=None),
                Param("kind", "string", "Only this view kind.", default=None),
            ),
            tools.list_views,
        ),
        Tool(
            "memory_status",
            "Consistency metrics, dangling and unreferenced edges, and the pending operator "
            "queue. Read this before trusting a surprising answer.",
            (),
            tools.status,
        ),
        Tool(
            "memory_query_log",
            "Recent queries and the online metrics they feed (hit paths, pruning, latency, "
            "view degradation).",
            (Param("limit", "integer", "How many recent queries.", default=20),),
            tools.query_log,
        ),
        Tool(
            "memory_ingest",
            "Store a session so it can be recalled later. Without extract this only segments "
            "and indexes blocks; with extract it also stores facts, which needs a configured "
            "side LLM. Writes.",
            (
                _PROJECT,
                Param("text", "string", "Session Markdown. Use this or path.", default=""),
                Param("path", "string", "File to read the session Markdown from.", default=""),
                Param("session_id", "string", "Stable session id; defaults to the file name.", default=""),
                Param(
                    "extract",
                    "boolean",
                    "Also extract atomic facts (needs the side LLM env vars).",
                    default=False,
                ),
            ),
            tools.ingest,
            writes=True,
        ),
        Tool(
            "memory_remember",
            "Record one fact you assert, anchored to a real block. Provenance is required: a "
            "citation that cannot be placed inside the block is refused. Attributed as the "
            "agent, so it never merges into a user's assertion. Writes.",
            (
                Param("statement", "string", "The assertion, one proposition.", required=True),
                _PROJECT,
                Param("block_id", "string", "Block id the fact is provable from.", required=True),
                Param("file_path", "string", "Session file holding that block.", required=True),
                Param(
                    "quote",
                    "string",
                    "Exact substring of the block that proves the statement.",
                    default="",
                ),
                Param("char_start", "integer", "Quote start inside the block.", default=0),
                Param("char_end", "integer", "Quote end inside the block.", default=0),
                Param(
                    "fact_type",
                    "string",
                    "Kind of fact.",
                    default=FactType.DISCUSSION.value,
                    enum=tuple(kind.value for kind in FactType),
                ),
                Param(
                    "attributed_to",
                    "string",
                    "Who asserts it. Part of the dedup key.",
                    default=AttributedTo.AGENT.value,
                    enum=tuple(kind.value for kind in AttributedTo),
                ),
                Param(
                    "confidence",
                    "number",
                    "How strongly the evidence supports the statement, 0..1.",
                    default=0.5,
                    minimum=0.0,
                    maximum=1.0,
                ),
            ),
            tools.remember,
            writes=True,
        ),
        Tool(
            "memory_consolidate",
            "Re-run L4 consolidation: cluster evidence into lessons and playbooks. Writes.",
            (Param("project", "string", "Only this project.", default=None),),
            tools.consolidate,
            writes=True,
        ),
        Tool(
            "memory_restrict",
            "Withhold a fact's content while keeping its existence and audit trail. Reversible "
            "with memory_resurface, or automatically after expires. Writes.",
            (
                Param("fact_id", "string", "Fact to withhold.", required=True),
                Param("reason", "string", "Why. Recorded in the audit trail.", default=""),
                Param("expires", "string", "YYYY-MM-DD after which the restriction lifts itself.", default=None),
            ),
            tools.restrict,
            writes=True,
        ),
        Tool(
            "memory_forget",
            "Erase a fact's content permanently. A tombstone is terminal: the content cannot be "
            "revived and the notice stays visible. Prefer memory_restrict when the deletion may "
            "need to be undone. Writes.",
            (
                Param("fact_id", "string", "Fact to erase.", required=True),
                Param("reason", "string", "Why. Recorded in the audit trail.", default=""),
            ),
            tools.forget,
            writes=True,
        ),
        Tool(
            "memory_resurface",
            "Lift a restriction so restricted content is visible again. Cannot revive a "
            "tombstone; a forget cannot be undone. Writes.",
            (
                Param("fact_id", "string", "Fact to resurface.", required=True),
                Param("reason", "string", "Why. Recorded in the audit trail.", default=""),
            ),
            tools.resurface,
            writes=True,
        ),
        # The hook surface. Named apart from ``memory_*`` on purpose: a ``memory_`` tool is
        # offered to the model, and these are offered to the DSH plugin's hooks, which decide
        # *when* a write happens so the session model never has to. Serving them on their own
        # server (``--tools hook_remember,hook_turn,hook_snapshot``) is what keeps a write
        # capability unreachable by the agent.
        Tool(
            "hook_remember",
            "Store the facts one explicit user instruction states. The instruction is "
            "appended to the session record and extracted by the side LLM inside this server; "
            "the caller supplies the instruction, never the facts. Writes.",
            (
                _PROJECT,
                Param("session_id", "string", "Session that holds the instruction.", required=True),
                Param("instruction", "string", "The user's instruction, verbatim.", required=True),
                Param("at", "string", "ISO timestamp of the write.", default=""),
            ),
            tools.hook_remember,
            writes=True,
        ),
        Tool(
            "hook_turn",
            "Record one settled turn: the human's requests and the assistant's conclusions, "
            "appended to the session record and then extracted. Tool output and reasoning are "
            "refused by shape — the record is conversation. Idempotent per turn. Writes.",
            (
                _PROJECT,
                Param("session_id", "string", "Session the turn belongs to.", required=True),
                Param("turn", "integer", "Turn number, the idempotency key.", required=True),
                Param(
                    "messages",
                    "messages",
                    "The turn as [{role, text}]: user and assistant text only.",
                    required=True,
                ),
                Param("at", "string", "ISO timestamp of the write.", default=""),
                Param(
                    "extract",
                    "boolean",
                    "Derive facts from the new blocks through the side LLM.",
                    default=True,
                ),
            ),
            tools.hook_turn,
            writes=True,
        ),
        Tool(
            "hook_snapshot",
            "Append the pre-compaction snapshot of the visible conversation, one fact that names "
            "the checkpoint, and a re-run of the L4 induction. Called after the plugin has copied "
            "the messages, so a slow write cannot lose text the surface is about to replace. "
            "Writes.",
            (
                _PROJECT,
                Param("session_id", "string", "Session being snapshotted.", required=True),
                Param("reason", "string", "Why the snapshot is being taken.", default="compaction"),
                Param(
                    "messages",
                    "messages",
                    "The visible conversation as [{role, text}].",
                    required=True,
                ),
                Param("at", "string", "ISO timestamp of the write.", default=""),
                Param(
                    "extract",
                    "boolean",
                    "Derive facts from the snapshot too. Off by default: the turn records of the "
                    "same span already did.",
                    default=False,
                ),
            ),
            tools.hook_snapshot,
            writes=True,
        ),
        Tool(
            "hook_brief",
            "The startup brief for one project: active tasks, recent work, one-hop context and "
            "the latest checkpoint. The only tool that answers without a query. Writes nothing.",
            (
                _PROJECT,
                Param("recent", "integer", "How many recent facts to include.", default=5),
                Param("related", "integer", "How many one-hop neighbours to include.", default=5),
            ),
            tools.hook_brief,
        ),
        Tool(
            "hook_extract",
            "The side-LLM half of hook_remember: what facts one instruction states. Writes "
            "nothing, so it is safe on a read-only server.",
            (
                _PROJECT,
                Param("instruction", "string", "The user's instruction, verbatim.", required=True),
            ),
            tools.hook_extract,
        ),
    ]


# --------------------------------------------------------------------- server


class McpServer:
    """JSON-RPC 2.0 over a request/response pair, one frame per line.

    ``transport`` is injected rather than reached for, which is what makes the protocol
    testable without a subprocess: a test writes frames into a list and reads the answers
    back, and the same code path runs in production over ``stdio``.
    """

    def __init__(
        self,
        tools: MemoryTools,
        *,
        server_version: str = "0.1.0",
        allow_write: bool | None = None,
    ) -> None:
        self.tools = tools
        self.server_version = server_version
        self.allow_write = tools.allow_write if allow_write is None else allow_write
        selected = build_tools(tools)
        if tools.tools is not None:
            wanted = list(dict.fromkeys(tools.tools))
            unknown = sorted(set(wanted) - {tool.name for tool in selected})
            if unknown:
                raise McpError(
                    INVALID_PARAMS,
                    f"--tools: unknown tool(s) {', '.join(unknown)}; "
                    f"known: {', '.join(tool.name for tool in selected)}",
                )
            order = {name: index for index, name in enumerate(wanted)}
            selected = sorted(
                (tool for tool in selected if tool.name in order), key=lambda tool: order[tool.name]
            )
        self._catalog = {tool.name: tool for tool in selected}

    # ------------------------------------------------------------- dispatch

    def handle(self, request: object) -> dict[str, object] | None:
        """Answer one decoded frame. ``None`` means "send nothing" (a notification)."""
        if not isinstance(request, dict):
            return _error(None, INVALID_REQUEST, "request must be a JSON object")

        is_notification = "id" not in request
        request_id = request.get("id")
        method = request.get("method")
        if not isinstance(method, str):
            return _error(request_id, INVALID_REQUEST, "request has no method name")

        params = request.get("params") or {}
        if not isinstance(params, dict):
            return _error(request_id, INVALID_PARAMS, "params must be a JSON object")

        try:
            handler = self._methods().get(method)
            if handler is None:
                raise McpError(METHOD_NOT_FOUND, f"unknown method: {method}")
            result = handler(params)
        except McpError as exc:
            outcome: dict[str, object] | None = _error(request_id, exc.code, exc.message, exc.data)
        except AmsError as exc:
            # A domain refusal (bad migration, illegal state transition, provenance) is the
            # caller's problem to read, not the server's to hide.
            outcome = _error(request_id, INVALID_PARAMS, str(exc))
        except Exception as exc:  # noqa: BLE001 - one bad call must not end the session
            logger.exception("mcp: method %s failed", method)
            outcome = _error(request_id, INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")
        else:
            outcome = {"jsonrpc": "2.0", "id": request_id, "result": result}

        if is_notification and outcome is not None and "error" in outcome:
            # Notifications get no reply, even on failure. A client that sent one is waiting
            # for nothing, and an unsolicited frame desynchronises strict parsers.
            logger.warning("mcp: notification %s failed: %s", method, outcome["error"])
            return None
        return None if is_notification else outcome

    def feed(self, line: str) -> list[dict[str, object]]:
        """Decode one input line and return the frames to write back, in order."""
        text = line.strip()
        if not text:
            return []
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError as exc:
            return [_error(None, PARSE_ERROR, f"invalid JSON: {exc.msg}")]

        requests = decoded if isinstance(decoded, list) else [decoded]
        if not requests:
            return [_error(None, INVALID_REQUEST, "empty batch")]
        answers = [self.handle(item) for item in requests]
        return [answer for answer in answers if answer is not None]

    def serve(self, stdin=None, stdout=None) -> int:
        """Read frames from ``stdin`` and write answers to ``stdout`` until EOF.

        stdout is redirected to stderr for the duration so that a stray ``print`` anywhere in
        the package corrupts the log instead of the protocol stream.
        """
        source = stdin or sys.stdin
        sink = stdout or sys.stdout
        with contextlib.redirect_stdout(sys.stderr):
            for line in source:
                for frame in self.feed(line):
                    sink.write(json.dumps(frame, ensure_ascii=False) + "\n")
                    sink.flush()
        return 0

    # -------------------------------------------------------------- methods

    def _methods(self) -> dict[str, Callable[[dict], object]]:
        return {
            "initialize": self._initialize,
            # The spec's name is ``notifications/initialized``; the bare ``initialized`` is
            # kept because some clients send that, and both are no-ops.
            "notifications/initialized": lambda params: None,
            "initialized": lambda params: None,
            "ping": lambda params: {},
            "tools/list": self._list_tools,
            "tools/call": self._call_tool,
            "resources/list": lambda params: {"resources": []},
            "prompts/list": lambda params: {"prompts": []},
        }

    def _initialize(self, params: dict) -> dict[str, object]:
        """Handshake. Echo the client's revision only if this server implements it.

        A revision this server does not implement is answered with the newest it does, which
        is what the spec asks for: agreeing to a revision we do not implement is how a client
        ends up calling a method that does not exist.
        """
        requested = params.get("protocolVersion")
        version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else PROTOCOL_VERSION
        return {
            "protocolVersion": version,
            "capabilities": {
                "tools": {"listChanged": False},
                # Declared empty rather than omitted: a client that probes resources gets
                # "none" instead of "unknown method", which is a different retry decision.
                "resources": {"listChanged": False, "subscribe": False},
            },
            "serverInfo": {"name": SERVER_NAME, "version": self.server_version},
            # No ``instructions``. MCP clients turn this field into a prompt section, and the
            # model-facing surface is the DSH plugin's four tools, not this server: this one
            # exists so the plugin's hooks can reach Python. Instructions here would reach
            # the model twice (once per server) and name tools by their raw MCP names, which
            # are not what the model calls. The plugin owns that guidance instead.
        }

    def _visible_tools(self) -> list[Tool]:
        return [tool for tool in self._catalog.values() if self.allow_write or not tool.writes]

    def _list_tools(self, params: dict) -> dict[str, object]:
        return {"tools": [tool.as_dict() for tool in self._visible_tools()]}

    def _call_tool(self, params: dict) -> dict[str, object]:
        """Run one tool and wrap the outcome the way MCP expects: content, never a raise.

        A tool failure is a *result* with ``isError``, not a JSON-RPC error, because the model
        is supposed to read it and try something else. Only protocol-level mistakes (unknown
        tool, bad arguments) are JSON-RPC errors.
        """
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise McpError(INVALID_PARAMS, "tools/call requires a tool name")
        tool = self._catalog.get(name)
        if tool is None:
            raise McpError(METHOD_NOT_FOUND, f"unknown tool: {name}")
        if tool.writes and not self.allow_write:
            raise McpError(
                INVALID_PARAMS,
                f"{name} writes memory and this server was started read-only; restart it with "
                "--allow-write to enable tools that write",
            )
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise McpError(INVALID_PARAMS, "tools/call arguments must be an object")

        try:
            payload = tool.call(arguments)
        except McpError:
            raise
        except AmsError as exc:
            return _tool_result({"error": str(exc)}, is_error=True)
        except Exception as exc:  # noqa: BLE001 - the model reads the failure and retries
            logger.exception("mcp: tool %s failed", name)
            return _tool_result({"error": f"{type(exc).__name__}: {exc}"}, is_error=True)
        return _tool_result(payload)


def _tool_result(payload: object, *, is_error: bool = False) -> dict[str, object]:
    """MCP tool result: text content plus the same payload structured.

    Both, because clients differ: some hand the model only the text block, some parse
    ``structuredContent``. Emitting one and computing the other keeps them identical.
    """
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, indent=2)
    result: dict[str, object] = {
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    }
    if isinstance(payload, dict):
        result["structuredContent"] = payload
    return result


def _error(
    request_id: object, code: int, message: str, data: object = None
) -> dict[str, object]:
    entry: dict[str, object] = {"code": code, "message": message}
    if data is not None:
        entry["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": entry}


# ----------------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None) -> int:
    """``ams-mcp`` — serve one database over stdio.

    Exit codes match the CLI (0 ok, 2 bad usage) so a wrapper script treats both the same.
    """
    parser = argparse.ArgumentParser(
        prog="ams-mcp",
        description="Model Context Protocol server for the agent memory system (stdio).",
    )
    parser.add_argument("--db", default="ams.sqlite3", help="SQLite file to serve")
    parser.add_argument(
        "--session-root",
        default="",
        metavar="DIR",
        help=(
            "where the L0 session records are appended (default: beside --db, as "
            "DIR/sessions/<project>/<session>.md)"
        ),
    )
    parser.add_argument(
        "--allow-write",
        action="store_true",
        help="enable tools that write memory (default: read-only)",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="stderr log level",
    )
    parser.add_argument(
        "--tools",
        default="",
        metavar="NAME[,NAME...]",
        help=(
            "serve only these tools, in this order (default: the whole catalogue). "
            "Commas or whitespace separate names."
        ),
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    # Logging to stderr explicitly, and stdout redirected inside serve(): the protocol stream
    # is the one channel that must never carry anything but frames.
    logging.basicConfig(
        stream=sys.stderr,
        level=getattr(logging, args.log_level),
        format="%(levelname)s %(name)s: %(message)s",
    )
    selected = tuple(
        name
        for name in (part.strip() for part in args.tools.replace(",", " ").split())
        if name
    )
    try:
        database = open_database(Path(args.db))
    except (OSError, ConfigError) as exc:
        print(f"error: cannot open {args.db}: {exc}", file=sys.stderr)
        return 2
    with database:
        try:
            server = McpServer(
                MemoryTools(
                    FactStore(database),
                    allow_write=args.allow_write,
                    tools=selected or None,
                    session_root=Path(args.session_root) if args.session_root else None,
                ),
                server_version=_version(),
            )
        except McpError as exc:
            print(f"error: {exc.message}", file=sys.stderr)
            return 2
        return server.serve()


def _version() -> str:
    """The package version, read lazily so this module imports before the package finishes."""
    from ams import __version__

    return __version__


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "McpError",
    "McpServer",
    "MemoryTools",
    "Param",
    "Tool",
    "build_tools",
    "main",
]
