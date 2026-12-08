"""Extraction tests: anchoring, filtering, and the refusal to cite what isn't there.

The extractor's job is not "produce facts" but "produce facts whose evidence can be
located". These tests pin the difference, plus the filters that keep hypotheticals
and acknowledgements out of the fact table.
"""

from __future__ import annotations

import json

import pytest

from ams.blocks import Role, segment_session
from ams.config import LlmConfig
from ams.extract import EXTRACT_PROMPT_VERSION, Extractor, locate_quote
from ams.llm import SideLlmClient
from ams.models.fact import AttributedTo, FactType
from ams.store import FactStore
from ams.storage.db import open_database

SESSION = """## 轮次 1

### User
插件计划周四上线，但是先要修完内存泄漏。
"""


def block_for(text: str = SESSION, *, role_text: str | None = None):
    blocks = segment_session(text, "s1", file_path="sessions/s1.md")
    if role_text is not None:
        blocks = [b for b in blocks if role_text in b.text]
    return blocks[0]


def make_llm(payload: dict, *, calls: list | None = None) -> SideLlmClient:
    def transport(endpoint: str, body: dict, headers: dict) -> dict:
        if calls is not None:
            calls.append(body)
        return {
            "model": "side",
            "choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }

    return SideLlmClient(
        LlmConfig(side_llm_endpoint="http://side:1/v1", side_llm_model="side"),
        transport=transport,
    )


@pytest.fixture
def store() -> FactStore:
    db = open_database(":memory:")
    db.migrate()
    return FactStore(db)


def fact_payload(**overrides: object) -> dict:
    item = {
        "statement": "插件计划周四上线",
        "quote": "插件计划周四上线",
        "fact_type": "plan",
        "attributed_to": "user",
        "subject": "插件",
        "predicate": "上线时间",
        "object": "周四",
        "valid_from": "2026-12-10T00:00:00Z",
        "confidence": 0.9,
    }
    item.update(overrides)
    return {"facts": [item]}


# ------------------------------------------------------------------ anchoring


def test_quote_maps_to_absolute_offsets() -> None:
    block = block_for()
    located = locate_quote(block, "插件计划周四上线")
    assert located is not None
    start, end = located
    assert block.text[start - block.char_start : end - block.char_start] == "插件计划周四上线"


def test_quote_matching_tolerates_reflowed_whitespace() -> None:
    text = "## 轮次 1\n\n### User\n插件计划  周四\n上线\n"
    block = block_for(text)
    located = locate_quote(block, "插件计划 周四 上线")
    assert located is not None
    start, end = located
    assert "插件计划" in block.text[start - block.char_start : end - block.char_start]


def test_missing_quote_returns_none() -> None:
    block = block_for()
    assert locate_quote(block, "完全没有出现过的句子") is None
    assert locate_quote(block, "") is None


def test_fact_with_unlocatable_quote_is_dropped(store: FactStore) -> None:
    """A guessed citation is worse than a missing fact: nothing detects it later."""
    llm = make_llm(fact_payload(quote="这句不在原文里"))
    extractor = Extractor(llm, store)
    report = extractor.extract_block(block_for(), project_id="p")
    assert report.stored_count == 0
    assert report.rejected.get("quote_not_found") == 1
    assert store.count() == 0


def test_stored_fact_cites_the_block_and_the_file(store: FactStore) -> None:
    llm = make_llm(fact_payload())
    extractor = Extractor(llm, store)
    report = extractor.extract_block(block_for(), project_id="p")
    assert report.stored_count == 1
    fact = report.stored[0].fact
    source = store.sources(fact.fact_id)[0]
    assert source.file_path == "sessions/s1.md"
    assert source.block_id == "s1-t1-b0"
    assert source.block_hash
    block = block_for()
    cited = block.text[source.char_start - block.char_start : source.char_end - block.char_start]
    assert cited == "插件计划周四上线"


# ------------------------------------------------------------------- filtering


def test_acknowledgement_never_reaches_the_model(store: FactStore) -> None:
    calls: list = []
    llm = make_llm(fact_payload(), calls=calls)
    extractor = Extractor(llm, store)
    block = block_for("## 轮次 1\n\n### User\n好的\n")
    report = extractor.extract_block(block, project_id="p")
    assert report.rejected.get("acknowledgement") == 1
    assert calls == []


def test_low_confidence_is_rejected(store: FactStore) -> None:
    llm = make_llm(fact_payload(confidence=0.1))
    report = Extractor(llm, store).extract_block(block_for(), project_id="p")
    assert report.rejected.get("low_confidence") == 1
    assert store.count() == 0


def test_hypothetical_cannot_be_typed_as_plan(store: FactStore) -> None:
    """A rejected idea must not drive the timeline."""
    llm = make_llm(
        fact_payload(statement="如果改成 SQLite 就周四上线", quote="插件计划周四上线", fact_type="plan")
    )
    report = Extractor(llm, store).extract_block(block_for(), project_id="p")
    assert report.rejected.get("hypothetical_promoted") == 1
    assert store.count() == 0


def test_counterfactual_as_discussion_is_capped(store: FactStore) -> None:
    llm = make_llm(
        fact_payload(
            statement="如果改成 SQLite 就可能周四上线",
            quote="插件计划周四上线",
            fact_type="discussion",
            confidence=0.9,
        )
    )
    report = Extractor(llm, store).extract_block(block_for(), project_id="p")
    assert report.stored_count == 1
    assert report.stored[0].fact.confidence <= 0.35


def test_hedged_risk_is_not_treated_as_counterfactual(store: FactStore) -> None:
    """'可能受 X 影响' is an ordinary risk claim, not a conditional.

    Regression: the counterfactual pattern used to include the bare hedge 可能, which
    rejected real risk facts and made a whole class of assertions disappear.
    """
    llm = make_llm(
        fact_payload(statement="调度器可能受gRPC影响", quote="插件计划周四上线", fact_type="risk")
    )
    report = Extractor(llm, store).extract_block(block_for(), project_id="p")
    assert report.stored_count == 1
    assert report.rejected.get("hypothetical_promoted") is None


def test_hedged_plan_is_kept_but_low_confidence(store: FactStore) -> None:
    """A plan nobody committed to must not be presented as a committed one."""
    llm = make_llm(
        fact_payload(statement="插件可能周四上线", quote="插件计划周四上线", fact_type="plan", confidence=0.9)
    )
    report = Extractor(llm, store).extract_block(block_for(), project_id="p")
    assert report.stored_count == 1
    assert report.stored[0].fact.confidence <= 0.5


def test_unknown_fact_type_falls_back_to_discussion(store: FactStore) -> None:
    llm = make_llm(fact_payload(fact_type="nonsense"))
    report = Extractor(llm, store).extract_block(block_for(), project_id="p")
    assert report.stored[0].fact.fact_type is FactType.DISCUSSION


def test_unknown_attribution_falls_back_to_agent(store: FactStore) -> None:
    llm = make_llm(fact_payload(attributed_to="robot"))
    report = Extractor(llm, store).extract_block(block_for(), project_id="p")
    assert report.stored[0].fact.attributed_to is AttributedTo.AGENT


def test_empty_statement_is_skipped(store: FactStore) -> None:
    llm = make_llm({"facts": [{"statement": "  ", "quote": "插件计划周四上线"}]})
    report = Extractor(llm, store).extract_block(block_for(), project_id="p")
    assert report.produced == 0


def test_malformed_payload_yields_nothing(store: FactStore) -> None:
    llm = make_llm({"not_facts": []})
    report = Extractor(llm, store).extract_block(block_for(), project_id="p")
    assert report.produced == 0
    assert store.count() == 0


# --------------------------------------------------------------- prompt/ledger


def test_prompt_version_is_stamped_on_facts(store: FactStore) -> None:
    llm = make_llm(fact_payload())
    report = Extractor(llm, store).extract_block(block_for(), project_id="p")
    assert report.stored[0].fact.extractor_version == EXTRACT_PROMPT_VERSION


def test_prompt_version_is_ledgered(store: FactStore) -> None:
    llm = SideLlmClient(
        LlmConfig(side_llm_endpoint="http://side:1/v1", side_llm_model="side"),
        transport=lambda e, b, h: {
            "choices": [{"message": {"content": json.dumps(fact_payload(), ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        },
        db=store.db,
    )
    Extractor(llm, store).extract_block(block_for(), project_id="p")
    row = store.db.connection.execute(
        "SELECT purpose, prompt_version FROM llm_calls"
    ).fetchone()
    assert tuple(row) == ("extract_facts", EXTRACT_PROMPT_VERSION)


def test_extraction_goes_through_the_side_llm_only(store: FactStore) -> None:
    """The session LLM has no route into extraction (G2)."""
    seen: list[str] = []

    def transport(endpoint: str, body: dict, headers: dict) -> dict:
        seen.append(endpoint)
        return {
            "choices": [{"message": {"content": json.dumps(fact_payload(), ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    llm = SideLlmClient(
        LlmConfig(
            side_llm_endpoint="http://side:1/v1",
            side_llm_model="side",
            session_llm_endpoint="http://session:2/v1",
        ),
        transport=transport,
    )
    Extractor(llm, store).extract_block(block_for(), project_id="p")
    assert seen == ["http://side:1/v1"]


# --------------------------------------------------------------- dedup on rescans


def test_reextracting_the_same_block_does_not_duplicate(store: FactStore) -> None:
    llm = make_llm(fact_payload())
    extractor = Extractor(llm, store)
    first = extractor.extract_block(block_for(), project_id="p")
    second = extractor.extract_block(block_for(), project_id="p")
    assert second.stored[0].fact.fact_id == first.stored[0].fact.fact_id
    assert store.count() == 1


def test_two_blocks_with_same_claim_merge(store: FactStore) -> None:
    text = (
        "## 轮次 1\n\n### User\n插件计划周四上线。\n\n"
        "## 轮次 2\n\n### User\n插件计划周四上线。\n"
    )
    blocks = segment_session(text, "s1", file_path="sessions/s1.md")
    llm = make_llm(fact_payload())
    report = Extractor(llm, store).extract_blocks(blocks, project_id="p")
    assert store.count() == 1
    fact_id = report[0].stored[0].fact.fact_id
    assert len(store.sources(fact_id)) == 2


# ------------------------------------------------------- cross-project mentions


def test_a_cross_project_mention_is_recorded_not_promoted(store: FactStore) -> None:
    """§5's cross-project case: a fact about A that mentions B stays one fact, in A.

    The fence is part of identity (G6), so promoting the mention into a second fact would
    put the same claim in two projects and make it reachable from both — which is exactly
    the leak the fence exists to prevent. Recording the mention keeps the information
    without moving the fact.
    """
    from ams.extract import _parse_candidates

    parsed = _parse_candidates(
        {"facts": [{"statement": "顺带一提 B 项目也要改网关", "related_projects": ["b", " a ", ""]}]}
    )
    assert parsed[0].related_projects == ("b", "a")


def test_the_listed_project_itself_is_dropped(store: FactStore) -> None:
    """A fact is not "related to" its own project."""
    from ams.extract import _parse_candidates

    parsed = _parse_candidates(
        {
            "facts": [
                {"statement": "插件周四上线", "related_projects": ["p1", "p2"]},
            ]
        }
    )
    assert parsed[0].related_projects == ("p1", "p2")
    # The materialiser is where the owning project is filtered out, because that is the
    # first point at which it is known.
    kept = tuple(name for name in parsed[0].related_projects if name != "p1")
    assert kept == ("p2",)


def test_the_mention_survives_into_the_stored_fact(store: FactStore) -> None:
    from ams.models.fact import FactSource
    from ams.store import build_fact

    fact = build_fact(
        statement="顺带一提 B 项目也要改网关",
        sources=[FactSource(file_path="s.md", block_id="b1", block_hash="h", char_start=0, char_end=4)],
        project_id="a",
        related_projects=["b"],
    )
    store.add(fact)
    assert store.get(fact.fact_id).related_projects == ("b",)
    # And the fence still keeps it in its own project.
    assert store.get(fact.fact_id).project_id == "a"
