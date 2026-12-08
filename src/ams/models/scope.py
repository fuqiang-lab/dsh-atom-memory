"""Scope: the fence every fact, edge and view belongs to."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Scope:
    """Retrieval and write fence.

    ``project_id`` is the default retrieval fence. Empty string means "no project
    fence" (global facts) and is normalised to ``""`` rather than ``None`` so that
    unique indexes stay effective — NULL columns silently disable uniqueness.
    """

    tenant_id: str
    project_id: str = ""

    def __post_init__(self) -> None:
        if not self.tenant_id:
            raise ValueError("tenant_id is required")
        if self.tenant_id != self.tenant_id.strip():
            raise ValueError("tenant_id must not carry surrounding whitespace")

    @property
    def key(self) -> str:
        return f"{self.tenant_id}/{self.project_id}"