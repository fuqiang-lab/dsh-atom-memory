"""Configuration, with LLM isolation enforced at construction time (design G2).

The rule that the session LLM takes no part in memory writes, maintenance or
retrieval cannot be left to discipline: a single shared endpoint would silently
route extraction through the very model whose context we are trying to protect.
So a shared endpoint is a startup failure, not a warning.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from ams.errors import ConfigError, LlmIsolationError


def _normalise_endpoint(endpoint: str) -> str:
    """Compare endpoints by host and port, ignoring scheme, path and trailing slash.

    ``http://127.0.0.1:8080/v1`` and ``http://127.0.0.1:8080/`` are the same service,
    and treating them as different would defeat the isolation check.
    """
    from urllib.parse import urlsplit

    value = endpoint.strip()
    if "://" not in value:
        value = f"http://{value}"
    parts = urlsplit(value)
    host = (parts.hostname or "").lower()
    port = parts.port
    if port is None:
        port = 443 if parts.scheme == "https" else 80
    if host in {"localhost", "127.0.0.1", "::1"}:
        host = "loopback"
    return f"{host}:{port}"


@dataclass(frozen=True, slots=True)
class LlmConfig:
    """Endpoint and model for the side LLM.

    ``session_llm_endpoint`` is stored here for one purpose only: the isolation check.
    AMS never sends a request to it.
    """

    side_llm_endpoint: str
    side_llm_model: str
    session_llm_endpoint: str = ""
    api_key: str = field(default="", repr=False)
    timeout_seconds: float = 60.0
    max_retries: int = 2

    def __post_init__(self) -> None:
        if not self.side_llm_endpoint:
            raise ConfigError("side_llm_endpoint is required")
        if not self.side_llm_model:
            raise ConfigError("side_llm_model is required")
        if self.timeout_seconds <= 0:
            raise ConfigError("timeout_seconds must be positive")
        if self.max_retries < 0:
            raise ConfigError("max_retries must be >= 0")
        if self.session_llm_endpoint:
            self.assert_isolated()

    def assert_isolated(self) -> None:
        """Fail if the side LLM shares an endpoint with the session LLM."""
        if not self.session_llm_endpoint:
            # Nothing to compare against: the caller did not declare a session LLM,
            # so isolation is vacuously true but unverified.
            return
        side = _normalise_endpoint(self.side_llm_endpoint)
        session = _normalise_endpoint(self.session_llm_endpoint)
        if side == session:
            raise LlmIsolationError(
                "side LLM endpoint must differ from the session LLM endpoint: "
                f"{self.side_llm_endpoint!r} resolves to {side}, same as "
                f"{self.session_llm_endpoint!r}. The session LLM must not take part in "
                "memory writes, maintenance or retrieval."
            )


@dataclass(frozen=True, slots=True)
class Config:
    """Top-level configuration."""

    db_path: Path
    llm: LlmConfig
    source_root: Path | None = None
    max_block_tokens: int = 512
    min_block_tokens: int = 64
    embedding_dim: int = 1024
    diffusion_max_depth: int = 1
    diffusion_max_nodes: int = 50
    diffusion_max_tokens: int = 2000

    def __post_init__(self) -> None:
        if self.max_block_tokens < self.min_block_tokens:
            raise ConfigError("max_block_tokens must be >= min_block_tokens")
        if self.diffusion_max_depth < 1:
            raise ConfigError("diffusion_max_depth must be >= 1")
        if self.embedding_dim <= 0:
            raise ConfigError("embedding_dim must be positive")

    @classmethod
    def from_env(cls, *, db_path: str | Path, source_root: str | Path | None = None) -> Config:
        """Build from environment variables.

        Deliberately reads only ``AMS_SIDE_LLM_*`` and ``AMS_SESSION_LLM_ENDPOINT``:
        a typo in a variable name must not silently fall back to the session model.
        """
        side_endpoint = os.environ.get("AMS_SIDE_LLM_ENDPOINT", "")
        side_model = os.environ.get("AMS_SIDE_LLM_MODEL", "")
        if not side_endpoint or not side_model:
            raise ConfigError(
                "AMS_SIDE_LLM_ENDPOINT and AMS_SIDE_LLM_MODEL must be set; "
                "the side LLM has no default"
            )
        return cls(
            db_path=Path(db_path),
            source_root=Path(source_root) if source_root else None,
            llm=LlmConfig(
                side_llm_endpoint=side_endpoint,
                side_llm_model=side_model,
                session_llm_endpoint=os.environ.get("AMS_SESSION_LLM_ENDPOINT", ""),
                api_key=os.environ.get("AMS_SIDE_LLM_API_KEY", ""),
            ),
        )