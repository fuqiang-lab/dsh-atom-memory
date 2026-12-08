"""Side LLM client (design G2).

Two responsibilities, both enforced rather than documented:

1. **Isolation** — the client refuses to be constructed against the session LLM's
   endpoint, and ``complete()`` is the only network path in AMS, so "no session LLM
   involvement" is a property of the module graph, not a promise.
2. **Cost attribution** — every call is appended to ``llm_calls`` with its purpose,
   prompt version and token counts. This is what makes "is reflection worth its
   tokens" answerable later; a counter that is not recorded at call time is never
   reconstructed correctly.

The transport is injected: tests use a ``transport`` callable and production uses
HTTP. That keeps the isolation and accounting logic testable without a network.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from ams.config import LlmConfig
from ams.errors import AmsError, LlmIsolationError
from ams.storage.db import Database

logger = logging.getLogger(__name__)

# Purposes are a closed set: an open string field would let a caller invent a purpose
# and break cost reporting without anyone noticing.
PURPOSES = frozenset(
    {
        "extract_facts",
        "judge_contradiction",
        "rank_candidates",
        "summarise_cluster",
        "derive_lesson",
        "derive_playbook",
        "verdict",
    }
)


class Transport(Protocol):
    """Minimal HTTP-ish transport: takes a payload, returns the response body dict."""

    def __call__(self, endpoint: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]: ...


@dataclass
class LlmResponse:
    text: str
    model: str
    tokens_in: int
    tokens_out: int
    latency_ms: int
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def cost_usd(self) -> float:
        """Cost is not computed here: pricing is deployment-specific and a wrong
        hard-coded rate is worse than a zero that is visibly unfilled."""
        return 0.0


class SideLlmClient:
    """The only sanctioned path to any model inside AMS."""

    def __init__(
        self,
        config: LlmConfig,
        *,
        transport: Transport | None = None,
        db: Database | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        # Re-check here as well as in LlmConfig: construction is the last chance to
        # refuse, and this is the object every caller actually touches.
        config.assert_isolated()
        self._config = config
        self._transport = transport or _http_transport
        self._db = db
        self._clock = clock
        self._calls = 0

    @property
    def model(self) -> str:
        return self._config.side_llm_model

    @property
    def call_count(self) -> int:
        return self._calls

    def complete(
        self,
        *,
        purpose: str,
        system: str,
        user: str,
        prompt_version: str = "",
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LlmResponse:
        """Run one completion, recording it for cost attribution."""
        if purpose not in PURPOSES:
            raise AmsError(
                f"unknown purpose {purpose!r}; expected one of {sorted(PURPOSES)}"
            )
        self._config.assert_isolated()

        payload: dict[str, Any] = {
            "model": self._config.side_llm_model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        headers = {"Content-Type": "application/json"}
        if self._config.api_key:
            headers["Authorization"] = f"Bearer {self._config.api_key}"

        started = self._clock()
        attempt = 0
        last_error: Exception | None = None
        while attempt <= self._config.max_retries:
            try:
                body = self._transport(self._config.side_llm_endpoint, payload, headers)
                break
            except Exception as exc:  # transport failures are retried, schema errors are not
                last_error = exc
                attempt += 1
                if attempt > self._config.max_retries:
                    self._record(
                        purpose=purpose,
                        prompt_version=prompt_version,
                        tokens_in=_estimate_prompt_tokens(system, user),
                        tokens_out=0,
                        ok=False,
                    )
                    raise AmsError(
                        f"side LLM call failed after {attempt} attempts: {exc}"
                    ) from exc
                logger.warning("side LLM attempt %d failed: %s", attempt, exc)
        else:  # pragma: no cover - loop always breaks or raises
            raise AmsError(f"side LLM call failed: {last_error}")

        latency_ms = int((self._clock() - started) * 1000)
        text = _extract_text(body)
        tokens_in = int(body.get("usage", {}).get("prompt_tokens", _estimate_prompt_tokens(system, user)))
        tokens_out = int(body.get("usage", {}).get("completion_tokens", len(text) // 4))
        self._calls += 1
        self._record(
            purpose=purpose,
            prompt_version=prompt_version,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            ok=True,
        )
        return LlmResponse(
            text=text,
            model=body.get("model", self._config.side_llm_model),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            raw=body,
        )

    def complete_json(
        self,
        *,
        purpose: str,
        system: str,
        user: str,
        prompt_version: str = "",
        max_tokens: int | None = None,
    ) -> Any:
        """Completion whose response must be a JSON document.

        Models wrap JSON in fences or add a sentence of preamble often enough that
        parsing is part of the contract, not the caller's problem.
        """
        response = self.complete(
            purpose=purpose,
            system=system,
            user=user,
            prompt_version=prompt_version,
            max_tokens=max_tokens,
        )
        return parse_json_block(response.text)

    # ------------------------------------------------------------- internals

    def _record(
        self, *, purpose: str, prompt_version: str, tokens_in: int, tokens_out: int, ok: bool
    ) -> None:
        if self._db is None:
            return
        for attempt in range(3):
            try:
                with self._db.transaction() as connection:
                    connection.execute(
                        "INSERT INTO llm_calls"
                        " (purpose, model, prompt_version, tokens_in, tokens_out, cost_usd, ok, at)"
                        " VALUES (?,?,?,?,?,?,?,?)",
                        (
                            purpose,
                            self._config.side_llm_model,
                            prompt_version,
                            tokens_in,
                            tokens_out,
                            0.0,
                            1 if ok else 0,
                            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._clock())),
                        ),
                    )
                return
            except Exception as exc:  # accounting must never fail a real call
                logger.warning("llm_calls write failed (attempt %d): %s", attempt + 1, exc)


def _estimate_prompt_tokens(system: str, user: str) -> int:
    return (len(system) + len(user)) // 4


def _extract_text(body: dict[str, Any]) -> str:
    """Pull the assistant text out of an OpenAI-compatible response."""
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise AmsError(f"side LLM response has no choices: {body!r:.200}")
    message = choices[0].get("message", {})
    content = message.get("content")
    if not isinstance(content, str):
        raise AmsError(f"side LLM response content is not text: {content!r:.120}")
    return content


def _strip_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def parse_json_block(text: str) -> Any:
    """Parse a JSON document out of model output, tolerating fences and preamble."""
    candidate = _strip_fence(text)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    # Fall back to the outermost balanced object/array.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = candidate.find(opener)
        end = candidate.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(candidate[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise AmsError(f"side LLM did not return JSON: {text[:200]!r}")


def _http_transport(
    endpoint: str, payload: dict[str, Any], headers: dict[str, str]
) -> dict[str, Any]:
    """Default transport: POST JSON to ``<endpoint>/chat/completions``."""
    import urllib.error
    import urllib.request

    url = endpoint.rstrip("/") + "/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise AmsError(f"side LLM HTTP {exc.code}: {detail}") from exc


__all__ = [
    "LlmResponse",
    "PURPOSES",
    "SideLlmClient",
    "Transport",
    "LlmIsolationError",
    "parse_json_block",
]