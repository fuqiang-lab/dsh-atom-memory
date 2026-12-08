"""Block segmentation (design G1).

A block is the unit of anchoring: it gets a stable id and a content hash, and every
fact cites a character range inside one. That makes the cut rule load-bearing in two
directions:

* too coarse — one edited sentence invalidates a whole wall of facts;
* too fine — facts have to stitch evidence across many tiny blocks, and the hash
  churn rate explodes on every append.

The rule here is the one fixed in review: hard-cut on round and role boundaries,
soft-cut inside a role at ``MAX_TOKENS``, merge undersized neighbours back up to
``MIN_TOKENS`` but only within the same role, and never let the merge cross a hard
boundary.

Token counts are estimated, not tokenised. A real tokeniser would tie the block
layout to one model's vocabulary, and the layout is stored in the source file — it
must stay reproducible by any reader, including one that has no tokeniser at all.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from enum import StrEnum

MAX_TOKENS = 512
MIN_TOKENS = 64

_ROLE_HEADER = re.compile(r"^\s*#{1,6}\s*(?P<label>.+?)\s*$")
_TOKEN_SPLIT = re.compile(r"[\s\u3000]+")
_CJK = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")
_CODE_FENCE = re.compile(r"^\s*(```|~~~)")


class Role(StrEnum):
    """Conversation role a block belongs to."""

    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    SYSTEM = "system"
    UNKNOWN = "unknown"


# Header labels that map onto a role. Matching is case-insensitive on the trimmed
# label prefix, because session files are written by tools, not by this module.
_ROLE_LABELS: tuple[tuple[str, Role], ...] = (
    ("user", Role.USER),
    ("assistant", Role.ASSISTANT),
    ("tool", Role.TOOL),
    ("system", Role.SYSTEM),
    ("用户", Role.USER),
    ("助手", Role.ASSISTANT),
    ("工具", Role.TOOL),
    ("系统", Role.SYSTEM),
)


@dataclass(frozen=True, slots=True)
class Block:
    """One anchored slice of source text."""

    block_id: str
    session_id: str
    round_index: int
    block_index: int
    role: Role
    char_start: int
    char_end: int
    text: str
    token_count: int
    block_hash: str
    in_code_fence: bool = False
    correction_of: str | None = None
    file_path: str = ""

    @property
    def length(self) -> int:
        return len(self.text)


@dataclass(slots=True)
class _Segment:
    """Internal working unit before ids and hashes are assigned."""

    round_index: int
    role: Role
    char_start: int
    char_end: int
    text: str
    in_code_fence: bool = False
    correction_of: str | None = None
    tokens: int = 0
    parts: list[str] = field(default_factory=list)


def estimate_tokens(text: str) -> int:
    """Cheap, model-independent token estimate.

    Whitespace-separated words plus one token per CJK character: CJK text does not
    use spaces, so whitespace counting alone reports ~1 token for a whole paragraph.
    Deliberately over-counts for mixed text rather than under-counting, since
    over-counting only produces more blocks.
    """
    if not text:
        return 0
    cjk = len(_CJK.findall(text))
    words = len(
        [
            word
            for word in _TOKEN_SPLIT.split(_CJK.sub(" ", text))
            if word
        ]
    )
    return cjk + words


def block_hash(text: str) -> str:
    """Content hash of a block.

    Trailing whitespace is stripped before hashing so that an editor appending a
    newline does not invalidate every fact citing the block — the hash guards
    against content edits, not against whitespace noise.
    """
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _role_from_label(label: str) -> Role | None:
    lowered = label.strip().lower()
    for prefix, role in _ROLE_LABELS:
        if lowered.startswith(prefix):
            return role
    return None


def _correction_target(lines: list[str]) -> str | None:
    """Read a ``corrects: <block_id>`` header if present."""
    for line in lines[:3]:
        match = re.match(r"^\s*(?:corrects|更正)\s*[:：]\s*(\S+)", line, re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def _split_paragraphs(text: str, base: int) -> list[tuple[int, int, str, bool]]:
    """Split a role section into paragraph-ish segments with absolute offsets.

    Offsets are exact: ``text[start - base : end - base]`` must equal the returned
    text, blank lines included. Provenance cites character ranges, so an off-by-one
    here would mis-cite every fact.

    A fenced code block is atomic: it is never split, whatever its token count, since
    splitting inside a fence produces text that no longer parses as code. Oversized
    fences are therefore allowed to exceed the token cap (design decision A/A).
    """
    segments: list[tuple[int, int, str, bool]] = []
    lines = text.splitlines(keepends=True)
    offset = base
    buffer: list[str] = []
    buffer_start = base
    buffer_is_fence = False
    in_fence = False

    def flush(end_offset: int) -> None:
        nonlocal buffer, buffer_start
        if not buffer:
            return
        chunk = "".join(buffer)
        if chunk.strip():
            # The end offset must describe *this* chunk, not the cursor: after a blank
            # line the cursor has already moved past it, and using it would report a
            # range longer than the cited text.
            segments.append((buffer_start, buffer_start + len(chunk), chunk, buffer_is_fence))
        buffer = []

    for line in lines:
        line_start = offset
        offset += len(line)

        if _CODE_FENCE.match(line):
            if not in_fence:
                # Close whatever prose preceded the fence, then start an atomic one.
                flush(line_start)
                in_fence = True
                buffer = [line]
                buffer_start = line_start
                buffer_is_fence = True
            else:
                buffer.append(line)
                in_fence = False
                flush(offset)
                buffer_start = offset
                buffer_is_fence = False
            continue

        if in_fence:
            buffer.append(line)
            continue

        if not line.strip():
            # Keep the blank line in the flushed range so the next segment starts
            # exactly where this one ended; no gap, no overlap.
            flush(offset)
            buffer_start = offset
            continue

        if not buffer:
            buffer_start = line_start
        buffer.append(line)
    flush(offset)
    return segments


def _merge_small(segments: list[_Segment], max_tokens: int, text: str) -> list[_Segment]:
    """Merge undersized neighbours, but only within the same round and role.

    The merged text is taken from the source slice ``text[start:end]`` rather than by
    concatenating the two chunks. Concatenation drops the blank line that separated
    them, so the merged block's text would be shorter than its own character range and
    every citation inside it would drift.
    """
    if not segments:
        return []

    merged: list[_Segment] = []
    pending: _Segment | None = None

    def stitch(left: _Segment, right: _Segment) -> _Segment:
        return _Segment(
            round_index=left.round_index,
            role=left.role,
            char_start=left.char_start,
            char_end=right.char_end,
            text=text[left.char_start : right.char_end],
            in_code_fence=left.in_code_fence,
            correction_of=left.correction_of,
            tokens=estimate_tokens(text[left.char_start : right.char_end]),
        )

    for segment in segments:
        if pending is None:
            pending = segment
            continue
        same_scope = (
            pending.round_index == segment.round_index
            and pending.role == segment.role
            and pending.correction_of == segment.correction_of
            and pending.in_code_fence == segment.in_code_fence
        )
        combined = estimate_tokens(text[pending.char_start : segment.char_end])
        if same_scope and combined <= max_tokens and (
            pending.tokens < MIN_TOKENS or segment.tokens < MIN_TOKENS
        ):
            pending = stitch(pending, segment)
            continue
        merged.append(pending)
        pending = segment
    if pending is not None:
        merged.append(pending)
    return merged


def _hard_split(segment: _Segment, max_tokens: int) -> list[_Segment]:
    """Split one oversized segment on paragraph, then sentence, then hard boundary.

    A fenced code segment is returned untouched even when oversized: cutting inside a
    fence yields text that no longer parses as code, and every fact extracted from a
    truncated snippet is wrong in a way nothing downstream can detect.
    """
    if segment.in_code_fence:
        return [segment]
    if segment.tokens <= max_tokens:
        return [segment]

    pieces: list[_Segment] = []
    # Prefer paragraph boundaries inside the segment.
    for start, end, text, in_fence in _split_paragraphs(segment.text, segment.char_start):
        piece = _Segment(
            round_index=segment.round_index,
            role=segment.role,
            char_start=start,
            char_end=end,
            text=text,
            in_code_fence=in_fence,
            correction_of=segment.correction_of,
            tokens=estimate_tokens(text),
        )
        if piece.tokens <= max_tokens:
            pieces.append(piece)
        else:
            pieces.extend(_split_sentences(piece, max_tokens))
    return pieces


_SENTENCE_BREAK = re.compile(r"(?<=[。！？!?\n])|(?<=[.]\s)")


def _split_sentences(segment: _Segment, max_tokens: int) -> list[_Segment]:
    """Sentence-level split; falls back to a hard character cut for runaway text."""
    out: list[_Segment] = []
    buffer = ""
    cursor = segment.char_start
    chunk_start = cursor
    for part in _SENTENCE_BREAK.split(segment.text):
        if not part:
            continue
        candidate = buffer + part
        if estimate_tokens(candidate) > max_tokens and buffer:
            out.append(_make_piece(segment, buffer, chunk_start))
            chunk_start += len(buffer)
            buffer = part
        else:
            buffer = candidate
    if buffer:
        out.append(_make_piece(segment, buffer, chunk_start))

    final: list[_Segment] = []
    for piece in out:
        if piece.tokens <= max_tokens:
            final.append(piece)
            continue
        # Last resort: a single "sentence" longer than the budget. Cut on characters,
        # proportional to the token overrun, and never on multi-byte boundaries.
        step = max(1, int(len(piece.text) * max_tokens / piece.tokens))
        for offset in range(0, len(piece.text), step):
            chunk = piece.text[offset : offset + step]
            final.append(
                _make_piece(segment, chunk, piece.char_start + offset)
            )
    return final


def _make_piece(parent: _Segment, text: str, char_start: int) -> _Segment:
    return _Segment(
        round_index=parent.round_index,
        role=parent.role,
        char_start=char_start,
        char_end=char_start + len(text),
        text=text,
        in_code_fence=parent.in_code_fence,
        correction_of=parent.correction_of,
        tokens=estimate_tokens(text),
    )


_HEADER_NOISE = re.compile(
    r"^(?:#\s|>\s?|- \[|[-*]\s+\w|```|---\s*$|title\s*:|\w+\s*:\s)", re.IGNORECASE
)


def _is_file_header(chunk: str) -> bool:
    """Whether an unattributed leading chunk is file metadata rather than content.

    Session files open with a title, frontmatter or a ``- [key] value`` list. None of
    it is memory content, and feeding it to the extractor would produce facts like
    "the session is titled X" (design decision A/A: header never becomes a block).
    """
    body = chunk.strip()
    if not body:
        return True
    return all(_HEADER_NOISE.match(line.strip()) for line in body.splitlines() if line.strip())


def _sectionize(text: str) -> list[tuple[int, Role, int, str]]:
    """Split a whole session file into (round, role, char_start, body) sections.

    Round numbering starts at 1. Text that appears before the first round or role
    header is either file metadata (dropped) or, if it looks like content, attributed
    to round 1 with an unknown role.
    """
    lines = text.splitlines(keepends=True)
    sections: list[tuple[int, Role, int, str]] = []
    round_index = 0
    role = Role.UNKNOWN
    offset = 0
    buffer_start: int | None = None
    buffer: list[str] = []
    seen_round = False

    def flush(end_offset: int) -> None:
        nonlocal buffer, buffer_start
        if buffer_start is not None and "".join(buffer).strip():
            sections.append((max(round_index, 1), role, buffer_start, "".join(buffer)))
        buffer = []
        buffer_start = None

    for line in lines:
        line_start = offset
        offset += len(line)
        header = _ROLE_HEADER.match(line)
        next_role = _role_from_label(header.group("label")) if header else None
        is_round_header = bool(
            re.match(r"^\s*#{1,6}\s*(?:轮次|turn|round)", line, re.IGNORECASE)
        )
        if is_round_header:
            flush(line_start)
            round_index += 1
            seen_round = True
            continue
        if next_role is not None and next_role is not role:
            flush(line_start)
            role = next_role
            buffer_start = offset
            continue
        if buffer_start is None:
            buffer_start = line_start
        buffer.append(line)
    flush(offset)

    if not seen_round:
        # No round structure at all: drop a leading metadata chunk only if it is the
        # first section and looks like a header.
        kept: list[tuple[int, Role, int, str]] = []
        for position, (round_number, section_role, start, body) in enumerate(sections):
            if position == 0 and section_role is Role.UNKNOWN and _is_file_header(body):
                continue
            kept.append((round_number, section_role, start, body))
        return kept

    # With round structure, an unattributed chunk before the first round header is the
    # title block, unless it reads as content.
    return [
        (round_number, section_role, start, body)
        for round_number, section_role, start, body in sections
        if not (section_role is Role.UNKNOWN and _is_file_header(body) and start == 0)
    ]


def segment_session(
    text: str,
    session_id: str,
    *,
    file_path: str = "",
    max_tokens: int = MAX_TOKENS,
    min_tokens: int = MIN_TOKENS,
) -> list[Block]:
    """Split one session's source text into anchored blocks.

    Block ids are ``<session8>-t<round>-b<index>`` where ``index`` counts blocks in
    that round. They are derived from position, not content, so appending to a
    session never renumbers existing blocks. ``file_path`` is carried onto every block
    because facts cite a file, not just a block id.
    """
    if max_tokens < min_tokens:
        raise ValueError("max_tokens must be >= min_tokens")
    session_key = re.sub(r"[^0-9A-Za-z]", "", session_id)[:8] or "session"

    raw: list[_Segment] = []
    for round_index, role, char_start, body in _sectionize(text):
        for seg_start, seg_end, seg_text, in_fence in _split_paragraphs(body, char_start):
            raw.append(
                _Segment(
                    round_index=round_index,
                    role=role,
                    char_start=seg_start,
                    char_end=seg_end,
                    text=seg_text,
                    in_code_fence=in_fence,
                    correction_of=_correction_target(seg_text.splitlines()),
                    tokens=estimate_tokens(seg_text),
                )
            )

    expanded: list[_Segment] = []
    for segment in raw:
        expanded.extend(_hard_split(segment, max_tokens))
    merged = _merge_small(expanded, max_tokens, text)

    blocks: list[Block] = []
    per_round: dict[int, int] = {}
    for segment in merged:
        index = per_round.get(segment.round_index, 0)
        per_round[segment.round_index] = index + 1
        blocks.append(
            Block(
                block_id=f"{session_key}-t{segment.round_index}-b{index}",
                session_id=session_id,
                round_index=segment.round_index,
                block_index=index,
                role=segment.role,
                char_start=segment.char_start,
                char_end=segment.char_end,
                text=segment.text,
                token_count=segment.tokens,
                block_hash=block_hash(segment.text),
                in_code_fence=segment.in_code_fence,
                correction_of=segment.correction_of,
                file_path=file_path,
            )
        )
    return blocks


def verify_offsets(text: str, blocks: list[Block]) -> None:
    """Assert every block's char range resolves to its own text.

    Provenance depends on these offsets being exact, so this is checked at build
    time rather than trusted; a drift here would silently mis-cite every fact.
    """
    for block in blocks:
        actual = text[block.char_start : block.char_end]
        if actual != block.text:
            raise ValueError(
                f"block {block.block_id} offset drift: "
                f"{actual[:32]!r} != {block.text[:32]!r}"
            )