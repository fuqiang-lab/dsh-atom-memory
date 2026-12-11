"""The L0 session record: append-only, re-segmentable, and safe to append to twice.

What matters here is the invariant every fact depends on: a citation is a character range inside a
block inside a file, so an append must leave every earlier block exactly where it was. A single
byte of drift turns every fact citing that file into a provenance mismatch, and nothing downstream
would notice until someone asked "on what grounds?".

The other half is idempotency. A hook can be retried by a harness that saw a timeout, and the file
is the only place to ask "did this already land" — so the marker lives in the round heading and a
repeated write returns the blocks it wrote the first time.
"""

from __future__ import annotations

import pytest

from ams.blocks import Role, segment_session
from ams.errors import AmsError
from ams.session_record import SessionRecord

SESSION = "session-0d7f26a3-64b3-4dee-977f-5357750bc19c"


def _record(tmp_path, **kwargs) -> SessionRecord:
    return SessionRecord(tmp_path, "global", SESSION, **kwargs)


def _blocks(text: str, record: SessionRecord, round_index: int | None = None):
    blocks = segment_session(text, record.block_session, file_path=record.file_path)
    if round_index is None:
        return blocks
    return [block for block in blocks if block.round_index == round_index]


def test_a_new_record_starts_with_a_header_and_one_round(tmp_path):
    record = _record(tmp_path)
    write = record.write_round(
        marker="turn=1",
        sections=[(Role.USER, "把会话记录接进生命周期。"), (Role.ASSISTANT, "已接入两个写入点。")],
        at="2026-12-11T07:00:00Z",
    )

    assert write.appended is True
    assert write.round_index == 1
    assert write.block_ids == ("0d7f26a3-t1-b0", "0d7f26a3-t1-b1")
    text = record.read()
    assert text.startswith("# 会话记录 session-0d7f26a3")
    assert "- 项目：global" in text
    # The header is file metadata and never becomes a block: it says nothing a fact could cite.
    assert all(not block.text.startswith("# 会话记录") for block in write.blocks)


def test_the_citation_range_quotes_the_text_it_cites(tmp_path):
    record = _record(tmp_path)
    instruction = "部署窗口定在周四晚八点"
    write = record.write_round(marker="remember=abc", sections=[(Role.USER, instruction)])
    block = write.blocks[0]
    text = record.read()

    assert text[block.char_start : block.char_end].strip() == instruction
    # And the block id is reproducible from the file alone, which is what lets a later reader
    # re-derive what a fact was anchored to.
    assert [item.block_id for item in _blocks(text, record)] == list(write.block_ids)


def test_an_append_does_not_move_an_earlier_block(tmp_path):
    """The invariant: earlier offsets and hashes survive the append byte for byte."""
    record = _record(tmp_path)
    first = record.write_round(marker="turn=1", sections=[(Role.USER, "第一轮的问题"), (Role.ASSISTANT, "第一轮的回答")])
    before = {block.block_id: (block.char_start, block.char_end, block.block_hash) for block in first.blocks}

    record.write_round(marker="turn=2", sections=[(Role.USER, "第二轮的问题"), (Role.ASSISTANT, "第二轮的回答")])
    after = {block.block_id: (block.char_start, block.char_end, block.block_hash) for block in _blocks(record.read(), record)}

    for block_id, expected in before.items():
        assert after[block_id] == expected, f"{block_id} moved: {expected} -> {after[block_id]}"


def test_a_repeated_marker_returns_the_round_it_already_wrote(tmp_path):
    record = _record(tmp_path)
    first = record.write_round(marker="turn=7", sections=[(Role.USER, "同一个轮次")])
    again = record.write_round(marker="turn=7", sections=[(Role.USER, "同一个轮次，重试")])

    assert again.appended is False
    assert again.round_index == first.round_index
    assert again.block_ids == first.block_ids
    assert record.read().count("## 轮次") == 1
    assert "重试" not in record.read(), "a duplicate write must not add text either"


def test_consecutive_messages_of_one_role_become_one_section(tmp_path):
    """A second role heading while the role is unchanged would be read back as text."""
    record = _record(tmp_path)
    write = record.write_round(marker="turn=1", sections=[(Role.USER, "第一句"), (Role.USER, "第二句")])

    text = record.read()
    assert text.count("### 用户") == 1
    assert write.blocks[0].text.strip() == "第一句\n\n第二句"


def test_nothing_to_write_is_an_error_rather_than_an_empty_round(tmp_path):
    record = _record(tmp_path)
    with pytest.raises(AmsError):
        record.write_round(marker="turn=1", sections=[(Role.USER, "   ")])
    with pytest.raises(AmsError):
        record.write_round(marker="   ", sections=[(Role.USER, "x")])


def test_a_section_ceiling_keeps_one_runaway_turn_from_bloating_the_file(tmp_path):
    record = _record(tmp_path, max_section_chars=50)
    write = record.write_round(marker="turn=1", sections=[(Role.USER, "长" * 500)])
    assert write.blocks[0].text.strip().endswith("…")
    assert len(write.blocks[0].text.strip()) <= 60


def test_an_imported_document_is_appended_verbatim(tmp_path):
    record = _record(tmp_path)
    document = "## 轮次 1\n\n### User\n\n从别处导入的一段话。\n"
    write = record.write_document(marker="ingest=abc", body=document, at="2026-12-11T07:00:00Z")

    assert write.appended is True
    assert "从别处导入的一段话。" in record.read()
    assert write.blocks, "the imported text has to segment, or nothing can cite it"
    assert record.write_document(marker="ingest=abc", body=document).appended is False


def test_the_record_name_is_derived_from_the_session_and_stays_inside_the_root(tmp_path):
    record = _record(tmp_path)
    # ``session-`` is the same prefix on every DSH session, so it is not information: the block
    # ids and the file name both key on the uuid.
    assert record.file_path == "sessions/global/0d7f26a3-64b3-4dee-977f-5357750bc19c.md"

    hostile = SessionRecord(tmp_path, "../../etc", "../../passwd")
    assert hostile.path.resolve().is_relative_to(tmp_path.resolve()), hostile.path
    assert ".." not in hostile.file_path


def test_rounds_are_numbered_by_position_so_block_ids_never_renumber(tmp_path):
    record = _record(tmp_path)
    rounds = [
        record.write_round(marker=f"turn={index}", sections=[(Role.USER, f"第 {index} 轮")])
        for index in range(1, 4)
    ]
    assert [write.round_index for write in rounds] == [1, 2, 3]
    assert [write.block_ids[0] for write in rounds] == [
        "0d7f26a3-t1-b0",
        "0d7f26a3-t2-b0",
        "0d7f26a3-t3-b0",
    ]
