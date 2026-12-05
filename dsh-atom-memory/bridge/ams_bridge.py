"""AMS sidecar for the DSH memory plugin.

Protocol: newline-delimited JSON over stdio.

    -> {"id": 1, "method": "configure", "params": {...}}
    <- {"id": 1, "ok": true, "result": {...}}
    <- {"id": 1, "ok": false, "error": {"code": "...", "message": "..."}}

The sidecar exists because DSH's Host is a Node process while AMS is a Python
library. It is the plugin's single backend: the Host never touches SQLite and
never keeps a memory copy (design §1.2). Standard output is reserved for
protocol frames; diagnostics go to stderr.
"""

from __future__ import annotations

import base64
import importlib
import importlib.util
import json
import os
import sys
import traceback
from typing import Any

PROTOCOL_VERSION = 1

# Runtime dependencies AMS imports. The plugin checks them before importing
# `ams`, so a missing pip package reports an actionable code instead of an
# opaque ModuleNotFoundError from inside the library.
REQUIRED_MODULES: tuple[tuple[str, str], ...] = (
    ("jieba", "jieba"),
    ("sqlite_vec", "sqlite-vec"),
    ("yaml", "PyYAML"),
)


class BridgeError(Exception):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


def missing_python_packages(
    find_spec: Any = None,
) -> tuple[list[str], list[str]]:
    """Return the import names and pip names of the runtime dependencies this interpreter lacks."""
    finder = find_spec or importlib.util.find_spec
    missing: list[str] = []
    packages: list[str] = []
    for module, package in REQUIRED_MODULES:
        try:
            spec = finder(module)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            missing.append(module)
            packages.append(package)
    return missing, packages


class Sidecar:
    def __init__(self) -> None:
        self.ams: Any = None
        self.scope: Any = None
        self.ams_module: Any = None
        self.settings: dict[str, Any] = {}
        self.provider_facts: dict[str, Any] = {}
        self.error: str | None = None

    # -- lifecycle ---------------------------------------------------------

    def configure(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.ams is not None:
            return self.health()

        lib_path = str(params.get("ams_lib_path") or "").strip()
        if lib_path:
            expanded = os.path.expanduser(lib_path)
            if expanded not in sys.path:
                sys.path.insert(0, expanded)
        self.settings = params

        missing, packages = missing_python_packages()
        if missing:
            message = "missing Python packages: " + ", ".join(packages)
            self.error = message
            raise BridgeError(
                "missing_python_dependencies",
                message,
                {
                    "missing": missing,
                    "packages": packages,
                    "python": sys.executable,
                },
            )

        try:
            ams_module = importlib.import_module("ams")
            from ams.config import Config, from_mapping, load as load_config
            from ams.scope import Scope
            from ams.service import Ams

            self.ams_module = ams_module
            ams_config_path = str(params.get("ams_config_path") or "").strip()
            overrides: dict[str, Any] = {}

            embedding = params.get("embedding") or {}
            side = params.get("side_llm") or {}
            if params.get("ams_db_path"):
                overrides["db_path"] = os.path.expanduser(str(params["ams_db_path"]))
            if embedding.get("dim"):
                overrides["embedding_dim"] = int(embedding["dim"])
            if embedding.get("model"):
                overrides["embedding_model"] = str(embedding["model"])
            if side.get("endpoint"):
                overrides["side_llm_endpoint"] = str(side["endpoint"])
            if side.get("model"):
                overrides["side_llm_model"] = str(side["model"])
            if not side.get("endpoint"):
                # Config.validate() requires a non-empty side_llm_endpoint.
                # The heuristic extractor is local; the sentinel documents it.
                overrides["side_llm_endpoint"] = "offline://heuristic"
            overrides.setdefault(
                "session_llm_endpoint",
                str(params.get("session_llm_endpoint") or ""),
            )

            if ams_config_path:
                config: Config = load_config(os.path.expanduser(ams_config_path), **overrides)
            else:
                config = from_mapping(overrides)

            local_settings = params.get("local_embedding") or {}
            if bool(local_settings.get("prefetch", True)) and str(local_settings.get("mode") or "auto").lower() != "off":
                self._prefetch_local_model(local_settings)

            from providers import build_providers  # sidecar-local module

            side_llm, embeddings, facts = build_providers(params)
            self.provider_facts = facts
            self.ams = Ams(config, side_llm=side_llm, embeddings=embeddings)
            self.scope = Scope(
                tenant_id=str(params.get("tenant_id") or "dsh"),
                user_id=str(params.get("user_id") or "local"),
                project_id=None,
            )
            self.error = None
            return self.health()
        except Exception as exc:  # noqa: BLE001 - reported through the protocol
            self.error = f"{type(exc).__name__}: {exc}"
            raise BridgeError("backend_unavailable", self.error) from exc

    def _prefetch_local_model(self, local_settings: dict[str, Any]) -> None:
        """首次启动就把本地向量权重拉下来，省掉用户"第一次写入才等下载"。

        失败只写 stderr：``build_providers`` 会据清单是否就绪决定用本地模型还是
        退回哈希，并把原因写进 ``providers.embedding_detail``。
        """
        from local_embeddings import (  # noqa: PLC0415 - sidecar 本地模块
            DEFAULT_CACHE_DIR,
            DEFAULT_MODEL_ID,
            LocalModelStore,
            spec_for,
        )

        from local_embeddings import resolve_sources  # noqa: PLC0415

        model_id = str(local_settings.get("model") or DEFAULT_MODEL_ID)
        cache_dir = str(local_settings.get("dir") or "") or str(DEFAULT_CACHE_DIR)
        allow_download = bool(local_settings.get("allow_download", True))
        try:
            spec = spec_for(model_id)
            store = LocalModelStore(cache_dir, allow_download=allow_download, timeout_s=30.0)
            if store.installed(spec):
                return
            sources = resolve_sources(
                spec,
                source=str(local_settings.get("source") or "auto"),
                custom_base=str(local_settings.get("source_url") or ""),
            )
            print(
                f"[ams_bridge] 下载本地向量模型 {model_id}（候选源：{', '.join(s.base for s in sources)}）",
                file=sys.stderr,
            )
            store.ensure(spec, sources)
            print(f"[ams_bridge] 本地向量模型已就绪：{model_id}", file=sys.stderr)
        except Exception:  # noqa: BLE001 - 预取失败不影响后端启动
            print("[ams_bridge] 本地向量模型预取失败：\n" + traceback.format_exc(), file=sys.stderr)

    # `dispatch` invokes every method as `method(params)`, so the methods that
    # use no parameters still have to declare one.
    def close(self, _params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.ams is not None:
            try:
                self.ams.close()
            finally:
                self.ams = None
        return {"closed": True}

    # -- helpers -----------------------------------------------------------

    def require_ams(self) -> Any:
        if self.ams is None:
            if self.error:
                raise BridgeError("backend_unavailable", self.error)
            raise BridgeError("not_configured", "configure must be called first")
        return self.ams

    def scope_of(self, params: dict[str, Any]) -> Any:
        raw = params.get("scope")
        if not raw:
            return self.scope
        from ams.scope import Scope

        return Scope.from_dict(raw)

    def _maybe_drain(self) -> None:
        ams = self.ams
        if ams is None:
            return
        try:
            if ams.drain_due():
                ams.process_tasks()
        except Exception:  # noqa: BLE001 - draining is best effort
            print("[ams_bridge] drain failed:\n" + traceback.format_exc(), file=sys.stderr)

    def health(self, _params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.ams is None:
            return {
                "available": False,
                "detail": self.error or "not configured",
                "providers": self.provider_facts,
            }
        version = getattr(self.ams_module, "__version__", "unknown")
        queue: dict[str, int] = {}
        try:
            queue = dict(self.ams.queue_depth())
        except Exception:  # noqa: BLE001
            pass
        return {
            "available": True,
            "version": version,
            "db_path": str(self.ams.config.db_path),
            "tenant_id": self.scope.tenant_id,
            "user_id": self.scope.user_id,
            "providers": self.provider_facts,
            "queue": queue,
        }

    # -- §10.1 writes ------------------------------------------------------

    def add_fact(self, params: dict[str, Any]) -> dict[str, Any]:
        ams = self.require_ams()
        texts = params.get("texts")
        if texts is None:
            texts = params.get("text")
        if isinstance(texts, str):
            messages: Any = texts
            count = 1
        elif isinstance(texts, list):
            messages = [str(item) for item in texts if str(item).strip()]
            count = len(messages)
        else:
            raise BridgeError("bad_request", "texts must be a string or an array of strings")
        if not count:
            raise BridgeError("bad_request", "no non-empty fact text")
        attributed_to = str(params.get("attributed_to") or "user")
        if attributed_to not in {"user", "agent", "external"}:
            raise BridgeError("bad_request", f"invalid attributed_to: {attributed_to}")
        source = str(params.get("source") or "auto")
        background = bool(params.get("background", True))
        receipt = ams.add_fact(
            messages,
            self.scope_of(params),
            attributed_to=attributed_to,
            background=background,
            source=source,
        )
        result = {
            "accepted": True,
            "background": background,
            "job_id": f"job_{receipt.task_id}" if receipt.task_id is not None else None,
            "memory_ids": list(receipt.ids),
            "extracted": getattr(receipt.result, "extracted", None),
            "duplicates": getattr(receipt.result, "duplicates", None),
        }
        return result

    def add_facts(self, params: dict[str, Any]) -> dict[str, Any]:
        """Write facts the Host already extracted.

        The Host extracts with the model DSH is configured with (its default
        chat model) when no explicit side LLM endpoint is set, so the sidecar
        receives finished atomic facts instead of a conversation. Dedup,
        embedding, and entity linking are identical to ``add_fact``.
        """
        ams = self.require_ams()
        method = getattr(ams, "add_facts", None)
        if method is None:
            raise BridgeError("unsupported", "AMS has no add_facts yet")
        raw = params.get("facts")
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, list):
            raise BridgeError("bad_request", "facts must be an array of strings")
        facts = [str(item).strip() for item in raw if str(item).strip()]
        if not facts:
            raise BridgeError("bad_request", "no non-empty fact text")
        attributed_to = str(params.get("attributed_to") or "user")
        if attributed_to not in {"user", "agent", "external"}:
            raise BridgeError("bad_request", f"invalid attributed_to: {attributed_to}")
        source = str(params.get("source") or "auto")
        receipt = method(
            facts,
            self.scope_of(params),
            attributed_to=attributed_to,
            source=source,
        )
        return {
            "accepted": True,
            "background": False,
            "job_id": None,
            "memory_ids": list(receipt.ids),
            "extracted": getattr(receipt.result, "extracted", None),
            "duplicates": getattr(receipt.result, "duplicates", None),
        }

    def add_lesson(self, params: dict[str, Any]) -> dict[str, Any]:
        ams = self.require_ams()
        from ams.lessons.context import TaskContext, ToolCall

        raw = params.get("task_context") or {}
        trace = tuple(
            ToolCall(
                name=str(call.get("name") or "tool"),
                arguments=call.get("arguments"),
                result=call.get("result"),
            )
            for call in raw.get("trace") or ()
        )
        context = TaskContext(
            task_id=str(raw.get("task_id") or "task"),
            task_type=str(raw.get("task_type") or "chat"),
            description=str(raw.get("description") or ""),
            outcome=str(raw.get("outcome") or "success"),
            trace=trace,
            error_summary=raw.get("error_summary"),
        )
        receipt = ams.add_lesson(
            context,
            self.scope_of(params),
            project_root=params.get("project_root"),
            background=bool(params.get("background", True)),
            source=str(params.get("source") or "auto"),
        )
        return {
            "accepted": True,
            "job_id": f"job_{receipt.task_id}" if receipt.task_id is not None else None,
            "memory_ids": list(receipt.ids),
        }

    def add_procedural(self, params: dict[str, Any]) -> dict[str, Any]:
        ams = self.require_ams()
        receipt = ams.add_procedural(
            [dict(call) for call in params.get("trace") or ()],
            self.scope_of(params),
            success=bool(params.get("success", True)),
            background=bool(params.get("background", True)),
        )
        return {
            "accepted": True,
            "job_id": f"job_{receipt.task_id}" if receipt.task_id is not None else None,
            "memory_ids": list(receipt.ids),
        }

    # -- §10.2 retrieval ---------------------------------------------------

    def search(self, params: dict[str, Any]) -> dict[str, Any]:
        ams = self.require_ams()
        query = str(params.get("query") or "").strip()
        if not query:
            raise BridgeError("bad_request", "query must not be empty")
        max_results = int(params.get("max_results") or 10)
        max_results = max(1, min(max_results, 50))
        self._maybe_drain()
        result = ams.search(
            query,
            self.scope_of(params),
            top_n=max(max_results * 5, 20),
        )
        memories = []
        for hit in result.memories[:max_results]:
            record = ams.get_memory(hit.memory_id)
            memories.append(
                {
                    "id": hit.memory_id,
                    "data": hit.data,
                    "score": round(float(hit.score), 6),
                    "type": getattr(record, "memory_type", "atomic_fact"),
                    "source": getattr(record, "source", "auto"),
                }
            )
        return {
            "memories": memories,
            "degraded": list(result.degraded),
            "cached": False,
        }

    def inject(self, params: dict[str, Any]) -> dict[str, Any]:
        ams = self.require_ams()
        query = str(params.get("query") or "").strip()
        if not query:
            raise BridgeError("bad_request", "query must not be empty")
        self._maybe_drain()
        block = ams.inject(query, self.scope_of(params))
        return {
            "text": block.render(),
            "degraded": list(block.degraded),
            "memory_ids": [
                entry.identifier for entry in block.entries if entry.kind == "memory"
            ],
            "rules": [entry.identifier for entry in block.entries if entry.kind == "rule"],
            "dropped": block.dropped,
        }

    # -- §10 forgetting ----------------------------------------------------

    def forget(self, params: dict[str, Any]) -> dict[str, Any]:
        ams = self.require_ams()
        memory_id = str(params.get("memory_id") or "").strip()
        if not memory_id:
            raise BridgeError("bad_request", "memory_id must not be empty")
        outcome = ams.forget_memory(
            memory_id,
            self.scope_of(params),
            reason=str(params.get("reason") or "user"),
        )
        return {
            "memory_id": outcome.memory_id,
            "status": outcome.status,
            "retention_until": outcome.retention_until,
            "links_moved": outcome.links_moved,
        }

    # -- §13.4–13.6 management --------------------------------------------

    def list_memories(self, params: dict[str, Any]) -> dict[str, Any]:
        ams = self.require_ams()
        method = getattr(ams, "list_memories", None)
        if method is None:
            raise BridgeError("unsupported", "AMS has no list_memories yet")
        page = int(params.get("page") or 1)
        page_size = int(params.get("page_size") or 20)
        return method(
            self.scope_of(params),
            page=page,
            page_size=page_size,
            query=params.get("query") or None,
            memory_type=params.get("memory_type") or None,
            source=params.get("source") or None,
            status=params.get("status") or None,
            created_after=params.get("created_after") or None,
            created_before=params.get("created_before") or None,
        )

    def update_memory(self, params: dict[str, Any]) -> dict[str, Any]:
        ams = self.require_ams()
        method = getattr(ams, "update_memory", None)
        if method is None:
            raise BridgeError("unsupported", "AMS has no update_memory yet")
        memory_id = str(params.get("memory_id") or params.get("id") or "").strip()
        data = str(params.get("data") or "").strip()
        if not memory_id or not data:
            raise BridgeError("bad_request", "memory_id and data are required")
        return method(memory_id, self.scope_of(params), data)

    def export_graph(self, params: dict[str, Any]) -> dict[str, Any]:
        ams = self.require_ams()
        method = getattr(ams, "export_graph", None)
        if method is None:
            raise BridgeError("unsupported", "AMS has no export_graph yet")
        return method(
            self.scope_of(params),
            max_nodes=min(int(params.get("max_nodes") or 200), 200),
            min_edge_weight=int(params.get("min_edge_weight") or 1),
        )

    def export_snapshot(self, params: dict[str, Any]) -> dict[str, Any]:
        ams = self.require_ams()
        method = getattr(ams, "export_snapshot", None)
        if method is None:
            raise BridgeError("unsupported", "AMS has no export_snapshot yet")
        payload = method(
            self.scope_of(params),
            include_vectors=bool(params.get("include_vectors", True)),
        )
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        return {
            "bytes": base64.b64encode(payload).decode("ascii"),
            "size": len(payload),
        }

    def import_snapshot(self, params: dict[str, Any]) -> dict[str, Any]:
        ams = self.require_ams()
        method = getattr(ams, "import_snapshot", None)
        if method is None:
            raise BridgeError("unsupported", "AMS has no import_snapshot yet")
        encoded = params.get("bytes") or ""
        try:
            payload = base64.b64decode(encoded, validate=True)
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("bad_request", f"snapshot is not valid base64: {exc}") from exc
        mode = str(params.get("mode") or "")
        if mode not in {"merge", "replace"}:
            raise BridgeError("bad_request", "mode must be merge or replace")
        return method(
            payload,
            self.scope_of(params),
            mode=mode,
            confirm=bool(params.get("confirm", False)),
        )

    # -- maintenance -------------------------------------------------------

    def drain(self, params: dict[str, Any]) -> dict[str, Any]:
        ams = self.require_ams()
        outcomes = ams.process_tasks(int(params.get("max_tasks") or 100))
        return {
            "processed": len(outcomes),
            "outcomes": [getattr(item, "status", str(item)) for item in outcomes],
            "queue": dict(ams.queue_depth()),
        }

    def queue(self, params: dict[str, Any]) -> dict[str, Any]:
        ams = self.require_ams()
        return {"queue": dict(ams.queue_depth())}

    # -- 向量模型迁移与本地模型 ---------------------------------------------
    #
    # 换 embedding 模型/维度后旧向量不可比，``reembed_all`` 是插件说明书 §13 的
    # 迁移入口。本地模型的下载/状态查询不依赖 AMS，因此不走 ``require_ams``。

    def _local_embedding_settings(self) -> dict[str, Any]:
        from local_embeddings import DEFAULT_CACHE_DIR, DEFAULT_MODEL_ID  # noqa: PLC0415

        local = self.settings.get("local_embedding") or {}
        return {
            "model": str(local.get("model") or DEFAULT_MODEL_ID),
            "dir": str(local.get("dir") or "") or str(DEFAULT_CACHE_DIR),
            "allow_download": bool(local.get("allow_download", True)),
            "source": str(local.get("source") or "auto").strip().lower() or "auto",
            "source_url": str(local.get("source_url") or "").strip(),
        }

    def local_model_status(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        from local_embeddings import local_model_status  # noqa: PLC0415 - sidecar 本地模块

        settings = self._local_embedding_settings()
        return local_model_status(
            model_id=str(settings["model"]),
            cache_dir=str(settings["dir"]),
            allow_download=bool(settings["allow_download"]),
            source=str(params.get("source") or settings["source"]),
            custom_base=str(params.get("source_url") or settings["source_url"]),
        )

    def local_model_download(self, params: dict[str, Any]) -> dict[str, Any]:
        from local_embeddings import LocalModelStore, spec_for  # noqa: PLC0415

        from local_embeddings import resolve_sources  # noqa: PLC0415

        settings = self._local_embedding_settings()
        model_id = str(params.get("model") or settings["model"])
        spec = spec_for(model_id)
        store = LocalModelStore(
            str(settings["dir"]),
            allow_download=bool(params.get("allow_download", settings["allow_download"])),
        )
        sources = resolve_sources(
            spec,
            source=str(params.get("source") or settings["source"]),
            custom_base=str(params.get("source_url") or settings["source_url"]),
        )
        store.ensure(spec, sources)
        return store.status(spec, sources)

    def reembed_all(self, _params: dict[str, Any] | None = None) -> dict[str, Any]:
        ams = self.require_ams()
        method = getattr(ams, "reembed_all", None)
        if method is None:
            raise BridgeError("unsupported", "AMS 尚未提供 reembed_all")
        result = method()
        return {
            "memories": int(result.get("memories", 0)),
            "entities": int(result.get("entities", 0)),
            "providers": self.provider_facts,
        }


METHODS = {
    "configure": "configure",
    "health": "health",
    "close": "close",
    "add_fact": "add_fact",
    "add_facts": "add_facts",
    "add_lesson": "add_lesson",
    "add_procedural": "add_procedural",
    "search": "search",
    "inject": "inject",
    "forget": "forget",
    "list_memories": "list_memories",
    "update_memory": "update_memory",
    "export_graph": "export_graph",
    "export_snapshot": "export_snapshot",
    "import_snapshot": "import_snapshot",
    "drain": "drain",
    "queue": "queue",
    "local_model_status": "local_model_status",
    "local_model_download": "local_model_download",
    "reembed_all": "reembed_all",
    "ping": None,
}


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "as_dict"):
        return _jsonable(value.as_dict())
    return str(value)


def dispatch(sidecar: Sidecar, request: dict[str, Any]) -> dict[str, Any]:
    request_id = request.get("id")
    method = str(request.get("method") or "")
    params = request.get("params") or {}
    try:
        if method == "ping":
            result: Any = {"pong": True, "protocol": PROTOCOL_VERSION}
        else:
            attribute = METHODS.get(method)
            if attribute is None:
                raise BridgeError("unknown_method", f"unknown method: {method}")
            result = getattr(sidecar, attribute)(params)
        return {"id": request_id, "ok": True, "result": _jsonable(result)}
    except BridgeError as exc:
        error: dict[str, Any] = {"code": exc.code, "message": exc.message}
        if exc.details:
            error["details"] = _jsonable(exc.details)
        return {"id": request_id, "ok": False, "error": error}
    except Exception as exc:  # noqa: BLE001 - never kill the sidecar
        print(f"[ams_bridge] {method} failed:\n" + traceback.format_exc(), file=sys.stderr)
        return {
            "id": request_id,
            "ok": False,
            "error": {"code": type(exc).__name__, "message": str(exc)},
        }


def main() -> int:
    for stream in (sys.stdin, sys.stdout):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:  # pragma: no cover - Python < 3.7
            pass
    sidecar = Sidecar()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            response = {
                "id": None,
                "ok": False,
                "error": {"code": "bad_json", "message": str(exc)},
            }
        else:
            if not isinstance(request, dict):
                response = {
                    "id": None,
                    "ok": False,
                    "error": {"code": "bad_request", "message": "request must be an object"},
                }
            else:
                response = dispatch(sidecar, request)
        sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    sidecar.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
