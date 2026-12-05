"""Provider adapters used by the AMS sidecar.

AMS injects two dependencies (说明书 §9.1): a side LLM for extraction and an
embedding model for vectors. This module keeps the sidecar dependency-free:

- ``OpenAIEmbeddings`` / ``HttpSideLLM`` speak the OpenAI-compatible HTTP API
  with ``urllib`` so no SDK is required.
- ``HashEmbeddings`` and ``HeuristicSideLLM`` are deterministic local fallbacks
  so the plugin still works offline (documented degradation, never silent).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request
from typing import Any, Sequence

from local_embeddings import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MODEL_ID,
    LocalModelStore,
    LocalModelUnavailable,
    LocalOnnxEmbeddings,
    spec_for,
)

_WORD_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)
_GREETING_RE = re.compile(
    r"^(你好|您好|hi|hello|hey|谢谢|多谢|thanks|thank you|ok|okay|好的|嗯+|收到|明白了?)[!!。.\s]*$",
    re.IGNORECASE,
)
_ROLE_RE = re.compile(r"^(user|assistant|system|tool)\s*[:：]\s*", re.IGNORECASE)
_QUESTION_RE = re.compile(r"[?？]\s*$")


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #


class HashEmbeddings:
    """Deterministic feature-hashing embedder (character n-grams).

    It is a *degraded* embedding: cosine similarity reflects lexical overlap
    of Chinese character bigrams and English words, not semantics. It exists so
    a fresh installation can store and retrieve memories before a real
    embedding endpoint is configured.
    """

    def __init__(self, dim: int = 1024, model: str = "hash-bigram") -> None:
        if dim <= 0:
            raise ValueError("embedding dim must be positive")
        self.dim = int(dim)
        self.model = model

    def _features(self, text: str) -> list[str]:
        normalized = " ".join((text or "").lower().split())
        features: list[str] = []
        chars = [char for char in normalized if not char.isspace()]
        features.extend(chars)
        features.extend(chars[index] + chars[index + 1] for index in range(len(chars) - 1))
        features.extend(_WORD_RE.findall(normalized))
        return features or [normalized]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dim
            for feature in self._features(text):
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vector[bucket] += sign
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append([value / norm for value in vector])
        return vectors


class OpenAIEmbeddings:
    """OpenAI-compatible ``POST {endpoint}/embeddings``."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        dim: int,
        *,
        api_key: str = "",
        timeout_s: float = 30.0,
    ) -> None:
        if not endpoint.strip():
            raise ValueError("embedding endpoint is empty")
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.dim = int(dim)
        self.api_key = api_key
        self.timeout_s = timeout_s

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint + "/embeddings",
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}" if self.api_key else "",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"embedding request failed: {exc}") from exc

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = self._post({"model": self.model, "input": list(texts)})
        rows = sorted(payload.get("data", []), key=lambda row: row.get("index", 0))
        vectors = [row.get("embedding") for row in rows]
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"embedding count mismatch: expected {len(texts)}, got {len(vectors)}"
            )
        for vector in vectors:
            if not isinstance(vector, list) or len(vector) != self.dim:
                raise RuntimeError(
                    f"embedding dimension mismatch: expected {self.dim}, got "
                    f"{len(vector) if isinstance(vector, list) else type(vector).__name__}"
                )
        return vectors


# --------------------------------------------------------------------------- #
# Side LLM
# --------------------------------------------------------------------------- #


class HttpSideLLM:
    """OpenAI-compatible chat completions returning a parsed JSON object."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        api_key: str = "",
        timeout_s: float = 30.0,
        max_retries: int = 1,
    ) -> None:
        if not endpoint.strip():
            raise ValueError("side LLM endpoint is empty")
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_retries = max(0, int(max_retries))

    def complete_json(self, *, system: str, user: str, timeout_ms: int) -> Any:
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        timeout = max(1.0, min(timeout_ms / 1000.0, self.timeout_s))
        last_error: Exception | None = None
        for _attempt in range(self.max_retries + 1):
            try:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                request = urllib.request.Request(
                    self.endpoint + "/chat/completions",
                    data=body,
                    method="POST",
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.api_key}" if self.api_key else "",
                    },
                )
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                content = data["choices"][0]["message"]["content"]
                return _parse_json(content)
            except Exception as exc:  # transport, shape, or JSON errors retry once
                last_error = exc
        raise RuntimeError(f"side LLM request failed: {last_error}")


def _parse_json(raw: str) -> Any:
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return json.loads(text)


class HeuristicSideLLM:
    """Deterministic offline extractor.

    Fact extraction gets a line-based implementation so rule-captured atomic
    facts can be written without any network. Entity, lesson, and procedural
    extraction return empty structures: linking and those pipelines are
    degraded, and the health report says so.
    """

    def complete_json(self, *, system: str, user: str, timeout_ms: int) -> Any:
        if "原子事实抽取器" in system:
            return {"facts": _extract_fact_lines(user)}
        if "实体抽取器" in system:
            return {"entities": []}
        if "经验教训抽取器" in system:
            return {}
        if "程序性记忆抽取器" in system:
            return {"steps": []}
        return {}


def _extract_fact_lines(user_prompt: str) -> list[str]:
    body = user_prompt
    start = body.find("对话：")
    if start >= 0:
        body = body[start + len("对话：") :]
    end = body.find("请按约定格式输出")
    if end >= 0:
        body = body[:end]
    facts: list[str] = []
    seen: set[str] = set()
    has_roles = bool(_ROLE_RE.search(body))
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        role_match = _ROLE_RE.match(line)
        if role_match:
            if role_match.group(1).lower() != "user":
                continue
            line = line[role_match.end() :].strip()
        elif has_roles:
            # Continuation of a non-user block: roles are present, so a bare
            # line belongs to the previous speaker; skip it defensively.
            continue
        if not line or len(line) < 4 or len(line) > 1000:
            continue
        if _GREETING_RE.match(line) or _QUESTION_RE.search(line):
            continue
        key = " ".join(line.split()).casefold()
        if key in seen:
            continue
        seen.add(key)
        facts.append(line)
        if len(facts) >= 50:
            break
    return facts


def _has_onnxruntime() -> bool:
    """推理后端是否可用：由插件自管的 venv 提供，缺失时只影响本地模型。"""
    import importlib.util  # noqa: PLC0415 - 只在装配时用一次

    try:
        return importlib.util.find_spec("onnxruntime") is not None
    except (ImportError, ValueError):  # pragma: no cover - 环境相关
        return False


def _local_embedding_settings(settings: dict[str, Any]) -> dict[str, Any]:
    local = settings.get("local_embedding") or {}
    mode = str(local.get("mode") or "auto").strip().lower()
    if mode not in {"auto", "off", "required"}:
        mode = "auto"
    return {
        "mode": mode,
        "model": str(local.get("model") or DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID,
        "dir": str(local.get("dir") or "").strip(),
        "allow_download": bool(local.get("allow_download", True)),
        "source": str(local.get("source") or "auto").strip().lower() or "auto",
        "source_url": str(local.get("source_url") or "").strip(),
    }


def _local_or_hash(settings: dict[str, Any], dim: int) -> tuple[Any, str, str]:
    """已安装的本地模型 → 离线哈希。

    返回 ``(embeddings, kind, detail)``：``detail`` 说明为什么没用本地模型，由健康
    检查原样展示（"降级不静默"）。``required`` 模式下不可用是启动失败，而不是悄悄
    换成哈希向量。
    """
    config = _local_embedding_settings(settings)
    if config["mode"] == "off":
        return HashEmbeddings(dim), "hash", "本地模型已关闭"
    cache_dir = os.path.expanduser(config["dir"]) if config["dir"] else str(DEFAULT_CACHE_DIR)
    try:
        spec = spec_for(config["model"])
        store = LocalModelStore(cache_dir, allow_download=config["allow_download"])
        if not store.installed(spec):
            raise LocalModelUnavailable(
                f"本地模型 {spec.model_id} 未安装",
                f"在设置页下载，或把权重放到 {store.directory(spec)}",
            )
        return LocalOnnxEmbeddings(spec, store.directory(spec), dim=dim), f"local:{spec.model_id}", ""
    except LocalModelUnavailable as exc:
        if config["mode"] == "required":
            raise RuntimeError(f"local embedding required but unavailable: {exc}") from exc
        hint = "；可在设置页改用魔搭镜像或填自定义下载链接"
        return HashEmbeddings(dim), "hash", f"{exc}{hint}"


def build_providers(settings: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
    """Build ``(side_llm, embeddings, facts)`` from the sidecar settings.

    向量模型的优先级：显式端点 → 已安装的本地模型 → 离线哈希。每次选择都写进
    ``facts``，设置页与健康检查据此说明"用的是哪一个、为什么降级"。
    """
    side = settings.get("side_llm") or {}
    embedding = settings.get("embedding") or {}
    fallback_mode = str(settings.get("fallback_mode") or "heuristic").lower()

    embedding_endpoint = str(embedding.get("endpoint") or "").strip()
    dim = int(embedding.get("dim") or 1024)
    embedding_detail = ""
    if embedding_endpoint:
        embeddings: Any = OpenAIEmbeddings(
            embedding_endpoint,
            str(embedding.get("model") or "text-embedding-3-small"),
            dim,
            api_key=str(embedding.get("api_key") or ""),
        )
        embedding_kind = "openai"
    else:
        embeddings, embedding_kind, embedding_detail = _local_or_hash(settings, dim)

    side_endpoint = str(side.get("endpoint") or "").strip()
    if side_endpoint:
        side_llm: Any = HttpSideLLM(
            side_endpoint,
            str(side.get("model") or "gpt-4o-mini"),
            api_key=str(side.get("api_key") or ""),
        )
        side_llm_kind = "http"
    elif fallback_mode == "strict":
        raise RuntimeError(
            "side LLM endpoint is required when ams_fallback_mode=strict"
        )
    else:
        side_llm = HeuristicSideLLM()
        # `host` documents that the Host extracts facts with the DSH model and
        # only entity/lesson extraction stays local.
        side_llm_kind = "host" if side.get("host") else "heuristic"

    facts = {
        "embedding": embedding_kind,
        "embedding_dim": dim,
        "embedding_detail": embedding_detail,
        "local_embedding": _local_embedding_settings(settings),
        "onnxruntime": _has_onnxruntime(),
        "side_llm": side_llm_kind,
        "degraded": [
            label
            for label, kind in (("embedding", embedding_kind), ("side_llm", side_llm_kind))
            if kind == "hash" or kind == "heuristic"
        ],
    }
    return side_llm, embeddings, facts