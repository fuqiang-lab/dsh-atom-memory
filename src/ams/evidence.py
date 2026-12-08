"""Answer-side provenance: turn a fact id back into quotable evidence.

The retrieval layer will eventually decide *which* facts are relevant; this module
decides what a caller is allowed to see *about* one fact. Keeping the two apart means
the access rules — tombstone notices, restriction, hash drift — are enforced in one
place instead of being re-derived by every renderer.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ams.models.fact import Lifecycle, Validity, Visibility
from ams.store import FactStore


class EvidenceState(StrEnum):
    QUOTABLE = "quotable"
    RESTRICTED = "restricted"
    DELETED = "deleted"
    SOURCE_CHANGED = "source_changed"
    NOT_FOUND = "not_found"


@dataclass(frozen=True, slots=True)
class Evidence:
    """One citation, resolved to text or to a reason it cannot be shown."""

    fact_id: str
    state: EvidenceState
    statement: str = ""
    block_id: str = ""
    file_path: str = ""
    quote: str = ""
    context: str = ""
    audit_note: str = ""

    @property
    def quotable(self) -> bool:
        return self.state is EvidenceState.QUOTABLE


def resolve(
    store: FactStore,
    fact_id: str,
    *,
    source_text: dict[str, tuple[int, str]] | dict[str, str] | None = None,
) -> Evidence:
    """Resolve one fact to its evidence.

    ``source_text`` maps block id to the block's current text, optionally paired with
    the block's absolute ``char_start``. Citation offsets are *file-absolute* (a fact
    cites a character range in the session file, not in the block), so the block offset
    is required to slice the block text. Accepting a bare string is still supported for
    callers whose blocks start at zero, but passing the pair is what keeps this honest.

    A block absent from ``source_text`` is reported as changed rather than quoting
    whatever the citation claims: the citation is a claim about the past, and the source
    is the authority.

    A tombstoned fact returns a *notice*, not its statement. The existence of the
    deletion stays visible — that is what stops a deleted memory from looking like a
    memory that never existed.
    """
    fact = store.get(fact_id)
    if fact is None:
        return Evidence(fact_id=fact_id, state=EvidenceState.NOT_FOUND)

    if fact.visibility is Visibility.TOMBSTONED:
        return Evidence(
            fact_id=fact_id,
            state=EvidenceState.DELETED,
            audit_note="此处曾有内容，已删除；审计记录保留",
        )
    if fact.visibility is Visibility.RESTRICTED:
        return Evidence(
            fact_id=fact_id,
            state=EvidenceState.RESTRICTED,
            audit_note="内容受限，仅保留存在性与审计信息",
        )
    if fact.lifecycle is not Lifecycle.ACTIVE:
        return Evidence(fact_id=fact_id, state=EvidenceState.NOT_FOUND)

    sources = store.sources(fact_id)
    if not sources:
        return Evidence(
            fact_id=fact_id,
            state=EvidenceState.SOURCE_CHANGED,
            statement=fact.statement,
            audit_note="无来源引用，不满足溯源要求",
        )

    source = sources[0]
    entry = (source_text or {}).get(source.block_id)

    if source_text is not None and entry is None:
        return Evidence(
            fact_id=fact_id,
            state=EvidenceState.SOURCE_CHANGED,
            statement=fact.statement,
            block_id=source.block_id,
            file_path=source.file_path,
            audit_note="原文块已不存在",
        )

    if fact.validity is Validity.INVALIDATED:
        return Evidence(
            fact_id=fact_id,
            state=EvidenceState.SOURCE_CHANGED,
            statement=fact.statement,
            block_id=source.block_id,
            file_path=source.file_path,
            audit_note="原文已变更且未重建，此事实不可作为主证据",
        )

    if entry is None:
        # No source text supplied: the citation cannot be verified, so report the
        # location without pretending to have checked it.
        return Evidence(
            fact_id=fact_id,
            state=EvidenceState.QUOTABLE,
            statement=fact.statement,
            block_id=source.block_id,
            file_path=source.file_path,
            quote="",
            audit_note="未提供原文，仅返回引用位置",
        )

    block_text, block_offset = _unpack(entry)
    local_start = source.char_start - block_offset
    local_end = source.char_end - block_offset
    if _slice(block_text, local_start, local_end) is None:
        return Evidence(
            fact_id=fact_id,
            state=EvidenceState.SOURCE_CHANGED,
            statement=fact.statement,
            block_id=source.block_id,
            file_path=source.file_path,
            audit_note="引用区间越界，原文可能已变更",
        )

    context_start = max(0, local_start - source.context_window)
    context_end = min(len(block_text), local_end + source.context_window)
    return Evidence(
        fact_id=fact_id,
        state=EvidenceState.QUOTABLE,
        statement=fact.statement,
        block_id=source.block_id,
        file_path=source.file_path,
        quote=block_text[local_start:local_end],
        context=block_text[context_start:context_end],
    )


def _unpack(entry: tuple[int, str] | str) -> tuple[str, int]:
    if isinstance(entry, tuple):
        return entry[1], entry[0]
    return entry, 0


def _slice(text: str, start: int, end: int) -> str | None:
    """The slice if the range is inside the text, else ``None``."""
    if start < 0 or end > len(text) or end < start:
        return None
    return text[start:end]


def render_citation(evidence: Evidence) -> str:
    """One-line citation string for context packing."""
    if evidence.state is EvidenceState.QUOTABLE:
        where = f"{evidence.file_path}#{evidence.block_id}" if evidence.block_id else evidence.file_path
        quote = f' «{evidence.quote}»' if evidence.quote else ""
        return f"{evidence.fact_id} @ {where}{quote}"
    return f"{evidence.fact_id} [{evidence.state}] {evidence.audit_note}".strip()