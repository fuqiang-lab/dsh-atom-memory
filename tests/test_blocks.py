"""Block segmentation tests.

The cut rule decides two things that are expensive to get wrong later: how much a
single source edit can invalidate, and whether fact citations can be resolved back
to exact text. Both are pinned here.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from ams.blocks import (
    MAX_TOKENS,
    MIN_TOKENS,
    Role,
    block_hash,
    estimate_tokens,
    segment_session,
    verify_offsets,
)

SESSION = """# Session s1

## 轮次 1

### User
把记忆系统重写一遍，先做块切分。

### Assistant
好的，先切块再抽事实。

## 轮次 2

### User
correction 更正：上一轮的块上限改成 512。
"""


def test_estimator_counts_cjk_without_spaces() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello world") == 2
    # CJK text has no spaces; whitespace counting alone would report 0.
    assert estimate_tokens("块切分器") == 4
    assert estimate_tokens("块 切分") == 3


def test_offsets_resolve_exactly() -> None:
    blocks = segment_session(SESSION, "s1")
    verify_offsets(SESSION, blocks)


def test_blocks_are_role_and_round_scoped() -> None:
    blocks = segment_session(SESSION, "s1")
    assert [b.role for b in blocks] == [Role.USER, Role.ASSISTANT, Role.USER]
    assert [b.round_index for b in blocks] == [1, 1, 2]


def test_block_ids_are_positional_and_stable() -> None:
    first = segment_session(SESSION, "s1")
    second = segment_session(SESSION, "s1")
    assert [b.block_id for b in first] == [b.block_id for b in second]
    assert first[0].block_id == "s1-t1-b0"
    assert first[1].block_id == "s1-t1-b1"
    assert first[2].block_id == "s1-t2-b0"


def test_appending_does_not_renumber_earlier_blocks() -> None:
    before = segment_session(SESSION, "s1")
    after = segment_session(SESSION + "\n### Assistant\n继续。\n", "s1")
    assert [b.block_id for b in after][: len(before)] == [b.block_id for b in before]


def test_role_change_hard_cuts() -> None:
    """Two short turns in different roles must not merge into one block."""
    text = "### User\n嗨\n\n### Assistant\n在\n"
    blocks = segment_session(text, "s1")
    assert [b.role for b in blocks] == [Role.USER, Role.ASSISTANT]


def test_round_change_hard_cuts() -> None:
    text = "## 轮次 1\n### User\n一\n\n## 轮次 2\n### User\n二\n"
    blocks = segment_session(text, "s1")
    assert [b.round_index for b in blocks] == [1, 2]
    assert [b.role for b in blocks] == [Role.USER, Role.USER]


def test_small_paragraphs_merge_within_role() -> None:
    text = "### User\n短句一\n\n短句二\n\n短句三\n"
    blocks = segment_session(text, "s1", min_tokens=64)
    assert len(blocks) == 1
    assert "短句一" in blocks[0].text and "短句三" in blocks[0].text


def test_oversized_section_is_split_under_the_cap() -> None:
    long_line = "这是一个很长的段落，" * 400
    text = f"### User\n{long_line}\n"
    blocks = segment_session(text, "s1")
    assert len(blocks) > 1
    assert max(b.token_count for b in blocks) <= MAX_TOKENS
    verify_offsets(text, blocks)


def test_code_fence_is_never_split() -> None:
    """An oversized fence stays whole: cutting it would make every extracted fact wrong."""
    code = "```python\n" + "\n".join(f"x{i} = {i}" for i in range(300)) + "\n```\n"
    text = f"### Assistant\n{code}"
    blocks = segment_session(text, "s1", max_tokens=16, min_tokens=8)
    assert len(blocks) == 1
    assert blocks[0].in_code_fence
    assert blocks[0].token_count > 16
    verify_offsets(text, blocks)


def test_code_fence_boundary_cuts_from_prose() -> None:
    text = "### Assistant\n说明如下\n```\ncode\n```\n后记\n"
    blocks = segment_session(text, "s1", min_tokens=1)
    fenced = [b for b in blocks if b.in_code_fence]
    assert len(fenced) == 1
    assert fenced[0].text.strip().startswith("```")
    assert fenced[0].text.strip().endswith("```")
    assert any(not b.in_code_fence for b in blocks)
    verify_offsets(text, blocks)


def test_correction_header_is_captured() -> None:
    text = "### User\ncorrects: s1-t1-b0\n块上限改成 512。\n"
    blocks = segment_session(text, "s1")
    assert blocks[0].correction_of == "s1-t1-b0"


def test_hash_ignores_trailing_whitespace() -> None:
    assert block_hash("内容\n") == block_hash("内容")


def test_hash_detects_content_edit() -> None:
    assert block_hash("内容 A") != block_hash("内容 B")


def test_min_tokens_above_max_is_rejected() -> None:
    with pytest.raises(ValueError):
        segment_session(SESSION, "s1", max_tokens=10, min_tokens=20)


def test_empty_session_yields_no_blocks() -> None:
    assert segment_session("", "s1") == []
    assert segment_session("\n\n\n", "s1") == []


def test_unknown_role_is_tracked_not_dropped() -> None:
    text = "# Session\n裸文本，没有角色头。\n"
    blocks = segment_session(text, "s1")
    assert len(blocks) == 1
    assert blocks[0].role is Role.UNKNOWN


def test_verify_offsets_catches_corruption() -> None:
    blocks = segment_session(SESSION, "s1")
    corrupted = replace(blocks[0], text="被篡改的文本")
    with pytest.raises(ValueError):
        verify_offsets(SESSION, [corrupted, *blocks[1:]])


def test_realistic_session_stays_under_cap() -> None:
    parts = []
    for round_index in range(1, 6):
        parts.append(f"## 轮次 {round_index}\n")
        parts.append("### User\n" + "请继续推进块切分。\n" * 5 + "\n")
        parts.append("### Assistant\n" + "已经完成，下一步是抽取器。\n" * 5 + "\n")
    text = "".join(parts)
    blocks = segment_session(text, "sess1234")
    verify_offsets(text, blocks)
    assert max(b.token_count for b in blocks) <= MAX_TOKENS
    assert len({b.block_id for b in blocks}) == len(blocks)
    assert MIN_TOKENS <= max(b.token_count for b in blocks)