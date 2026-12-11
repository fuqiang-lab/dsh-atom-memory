"""L0 session records: the append-only Markdown every fact cites (design §2).

§1 makes the raw conversation the only content source of truth, and anchoring is a promise
about *files*: a fact cites ``(file, block, char range)``, so a citation that names a file
nobody can open is decoration. The hooks therefore write their text here rather than naming a
synthetic path.

Three properties decide the file format, and each of them is a way this can go wrong:

**Appending must not move what is already written.** Every stored ``fact_sources`` row holds a
file-absolute character range, so an append is only safe if every earlier block keeps its
offsets and hash. That is why a write is always one *round* (a hard boundary for
:func:`ams.blocks.segment_session`), and why nothing is ever rewritten in place.

**A retried write must not duplicate a round.** A hook may be retried by a harness that saw a
timeout, and the file is the only place to look for "did this already land". Each round carries
an ``<!-- ams … -->`` marker in its heading — which the segmenter skips, so it never becomes
block text — and a write whose marker is already present returns the blocks it wrote before.

**The heading must survive the segmenter's own rules.** Round headings match
``轮次|turn|round`` and role headings match the labels ``用户``/``助手``, so the two readers (this
module and :mod:`ams.blocks`) agree about where a block starts without either of them
special-casing the other.

Nothing here composes a fact or calls a model: this module owns the source file, and
:class:`ams.mcp_server.MemoryTools` owns what memory is derived from it.
"""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ams.blocks import Block, Role, segment_session, verify_offsets
from ams.errors import AmsError

#: Round headings, as ``ams.blocks`` recognises them. Counted here for the next round number,
#: because block ids are positional: ``<session8>-t<round>-b<index>``.
_ROUND_HEADING = re.compile(r"(?m)^\s*#{1,6}\s*(?:轮次|turn|round)", re.IGNORECASE)

_ROLE_TITLES: dict[Role, str] = {
    Role.USER: "用户",
    Role.ASSISTANT: "助手",
    Role.TOOL: "工具",
    Role.SYSTEM: "系统",
    Role.UNKNOWN: "其他",
}

_UNSAFE_NAME = re.compile(r"[^0-9A-Za-z._\u4e00-\u9fff-]")

#: How the sub-directory of the source root is named. The stored citation uses this prefix, so
#: it is part of the contract an operator reads in a citation: ``sessions/<project>/<session>.md``.
RECORDS_DIR = "sessions"

#: A hard ceiling per written section. The caller bounds its own text (the plugin sends an
#: excerpt, not a transcript); this is the second line of defence, because a runaway hook write
#: would bloat a file that is appended to for the life of the session.
MAX_SECTION_CHARS = 20_000


@dataclass(frozen=True, slots=True)
class RoundWrite:
    """What one write put in a record file, or what it found already there."""

    file_path: str
    round_index: int
    appended: bool
    blocks: tuple[Block, ...]

    @property
    def block_ids(self) -> tuple[str, ...]:
        return tuple(block.block_id for block in self.blocks)

    @property
    def char_range(self) -> tuple[int, int]:
        """The whole round as one range: from the first block's start to the last one's end."""
        if not self.blocks:
            return (0, 0)
        return (self.blocks[0].char_start, self.blocks[-1].char_end)


def _slug(value: str, fallback: str) -> str:
    """A path-safe name for one project or session id.

    Kept close to the original rather than hashed, because the citation is meant to be
    readable: an operator following ``sessions/global/session-0d7f26a3-….md`` should be able to
    find the file by eye.
    """
    cleaned = _UNSAFE_NAME.sub("-", (value or "").strip()).strip("-._")
    return (cleaned or fallback)[:80]


class SessionRecord:
    """One append-only Markdown file per (project, session), under a source root."""

    def __init__(
        self,
        root: str | Path,
        project: str,
        session_id: str,
        *,
        max_section_chars: int = MAX_SECTION_CHARS,
    ) -> None:
        self.root = Path(root)
        self.project = (project or "").strip()
        self.session_id = (session_id or "").strip() or "inline"
        self.max_section_chars = max_section_chars

    @property
    def block_session(self) -> str:
        """The id the *block ids* are derived from.

        ``segment_session`` keeps the first eight alphanumerics of the session id, which for
        DSH's ``session-<uuid>`` is ``session0`` for every session on the machine — the same block
        id in every record file, so ``by_block()`` would answer with another session's facts.
        Dropping the prefix leaves the uuid: ids stay short, unique, and readable in a citation.
        """
        stripped = re.sub(r"^session[-_]", "", self.session_id, flags=re.IGNORECASE)
        return stripped or self.session_id

    # ------------------------------------------------------------------ paths

    @property
    def path(self) -> Path:
        """Absolute path of the record file (not necessarily present yet)."""
        return self.root / self.file_path

    @property
    def file_path(self) -> str:
        """The path a fact cites: relative to the source root, POSIX separators.

        Relative because the memory must survive the directory being moved — the same reason
        the CLI stores a session file's name rather than its absolute path.
        """
        project = _slug(self.project, "unscoped")
        # The same id the block ids use, so a citation reads as one thing:
        # ``sessions/<project>/<session>.md#<session>-t<round>-b<index>``.
        session = _slug(self.block_session, "session")
        return f"{RECORDS_DIR}/{project}/{session}.md"

    # ------------------------------------------------------------------- read

    def read(self) -> str:
        """The whole record, or ``''`` when this session has not been written yet."""
        path = self.path
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8")

    # ------------------------------------------------------------------ write

    def write_round(
        self,
        *,
        marker: str,
        sections: Sequence[tuple[Role, str]],
        at: str = "",
    ) -> RoundWrite:
        """Append one round, or return the round an identical marker already wrote.

        ``marker`` is the write's identity (``turn=3``, ``snapshot=compaction``, ``remember=…``)
        and must be stable across retries: it is looked up in the file, not in memory, because
        the plugin's retry and the next process both see only the file.
        """
        marker = marker.strip()
        if not marker:
            raise AmsError("session record: a round needs a marker to be idempotent")
        rendered = _render_sections(sections, self.max_section_chars)
        if not rendered:
            raise AmsError("session record: nothing to write (every section was empty)")

        existing = self.read()
        marker_line = f"<!-- ams {marker} -->"
        if marker_line in existing:
            round_index = _round_of(existing, marker_line)
            return RoundWrite(
                file_path=self.file_path,
                round_index=round_index,
                appended=False,
                blocks=self._blocks_in(existing, round_index),
            )

        round_index = len(_ROUND_HEADING.findall(existing)) + 1
        text = existing + self._render_round(existing, round_index, marker_line, rendered, at)
        self._write(text)
        return RoundWrite(
            file_path=self.file_path,
            round_index=round_index,
            appended=True,
            blocks=self._blocks_in(text, round_index),
        )

    # --------------------------------------------------------------- internals

    def write_document(self, *, marker: str, body: str, at: str = "") -> RoundWrite:
        """Append a whole document as one round, verbatim.

        For text that arrives already written (a backfilled session, a transcript an operator
        imported): it comes with its own headings, so wrapping it in ``###`` sections would
        rewrite the author's structure. It is still one round, so it still cannot disturb an
        earlier one.
        """
        marker = marker.strip()
        if not marker:
            raise AmsError("session record: a round needs a marker to be idempotent")
        text = (body or "").strip()
        if not text:
            raise AmsError("session record: nothing to write (the document was empty)")

        existing = self.read()
        marker_line = f"<!-- ams {marker} -->"
        if marker_line in existing:
            round_index = _round_of(existing, marker_line)
            # ``from_round``: the document's own round headings put its text after the round the
            # marker opens, so the blocks this write produced may start later than that round.
            return RoundWrite(
                file_path=self.file_path,
                round_index=round_index,
                appended=False,
                blocks=self._blocks_in(existing, round_index, from_round=True),
            )

        round_index = len(_ROUND_HEADING.findall(existing)) + 1
        text_out = existing + self._render_round(existing, round_index, marker_line, f"{text}\n", at)
        self._write(text_out)
        # ``from_round``: an imported document brings its own round headings, so the text appended
        # here may segment into several rounds. They are all this write's, and the next append
        # still numbers itself after the last of them.
        return RoundWrite(
            file_path=self.file_path,
            round_index=round_index,
            appended=True,
            blocks=self._blocks_in(text_out, round_index, from_round=True),
        )

    def _header(self, at: str) -> str:
        return (
            f"# 会话记录 {self.session_id}\n"
            "\n"
            f"- 项目：{self.project or '(未设置)'}\n"
            f"- 会话：{self.session_id}\n"
            f"- 建立：{at or '(未知)'}\n"
        )

    def _render_round(
        self,
        existing: str,
        round_index: int,
        marker_line: str,
        rendered: str,
        at: str,
    ) -> str:
        """The new round, plus the file header when this is the first one.

        The blank line that separates two rounds belongs to the *previous* section once the file
        is re-read. That is safe only because ``block_hash`` strips trailing whitespace before
        hashing, and ``test_session_record`` pins it: an append must not change an earlier
        block's hash, or every fact citing it becomes a provenance mismatch.
        """
        stamp = f"（{at}）" if at else ""
        heading = f"## 轮次 {round_index}{stamp} {marker_line}\n"
        if not existing:
            return f"{self._header(at)}\n{heading}\n{rendered}"
        separator = "\n" if existing.endswith("\n") else "\n\n"
        return f"{separator}{heading}\n{rendered}"

    def _write(self, text: str) -> None:
        """Replace the file atomically: a reader never sees a half-written record."""
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temp = tempfile.mkstemp(prefix=".record-", dir=str(path.parent))
        try:
            with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
            os.replace(temp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temp)
            raise

    def _blocks_in(self, text: str, round_index: int, *, from_round: bool = False) -> tuple[Block, ...]:
        blocks = segment_session(text, self.block_session, file_path=self.file_path)
        try:
            verify_offsets(text, blocks)
        except ValueError as exc:  # pragma: no cover - defensive: segmentation is tested
            raise AmsError(f"session record: {exc}") from exc
        selected = tuple(
            block
            for block in blocks
            if (block.round_index >= round_index if from_round else block.round_index == round_index)
        )
        if not selected:
            raise AmsError(
                f"session record: round {round_index} segmented into no blocks "
                f"({self.file_path})"
            )
        return selected


def _render_sections(sections: Sequence[tuple[Role, str]], limit: int) -> str:
    """Role sections, in the order given, with the labels the segmenter reads back.

    Consecutive sections of one role are merged here rather than trusted from the caller: a second
    ``### 用户`` heading while the section is already the user's is not a role change, so the
    segmenter would read the heading itself as text and every citation into that round would
    include a stray ``###``. Alternation is a property of the file format, so it is enforced where
    the format is written.
    """
    merged: list[tuple[Role, str]] = []
    for role, text in sections:
        body = (text or "").strip()
        if not body:
            continue
        if len(body) > limit:
            body = body[:limit].rstrip() + "…"
        if merged and merged[-1][0] is role:
            merged[-1] = (role, f"{merged[-1][1]}\n\n{body}")
        else:
            merged.append((role, body))
    return "\n".join(f"### {_ROLE_TITLES.get(role, '其他')}\n\n{body}\n" for role, body in merged)


def _round_of(text: str, marker_line: str) -> int:
    """The round a marker sits in, counted the way the segmenter counts rounds."""
    round_index = 0
    for line in text.splitlines():
        if _ROUND_HEADING.match(line):
            round_index += 1
        if marker_line in line:
            return max(round_index, 1)
    raise AmsError(f"session record: marker {marker_line!r} is in no round")
