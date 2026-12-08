"""Evidence resolution and evaluation harness tests.

Two things are under test here. First, that a caller can only see what the access
rules allow: tombstones and restrictions return notices, not content. Second, that the
P0a gate is measured honestly — a debatable label must leave the denominator, and a
paraphrase must not be counted twice.
"""

from __future__ import annotations

import json

import pytest

from ams.bench import (
    Label,
    Prediction,
    load_eval_set,
    score,
)
from ams.blocks import segment_session
from ams.evidence import EvidenceState, render_citation, resolve
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.provenance import reconcile_block
from ams.store import FactStore, build_fact
from ams.storage.db import open_database

SESSION = "## 轮次 1\n\n### User\n插件计划周四上线。\n"


@pytest.fixture
def store() -> FactStore:
    db = open_database(":memory:")
    db.migrate()
    return FactStore(db)


def seed(store: FactStore):
    block = segment_session(SESSION, "s1", file_path="s.md")[0]
    quote = "插件计划周四上线"
    offset = block.text.find(quote)
    source = FactSource(
        file_path="s.md",
        block_id=block.block_id,
        block_hash=block.block_hash,
        char_start=block.char_start + offset,
        char_end=block.char_start + offset + len(quote),
        context_window=4,
    )
    fact = build_fact(
        statement=quote,
        sources=[source],
        project_id="p",
        fact_type=FactType.PLAN,
        attributed_to=AttributedTo.USER,
        subject="插件",
        predicate="上线",
        object_="周四",
    )
    store.add(fact)
    return block, fact


# ------------------------------------------------------------------- evidence


def test_quotable_fact_returns_quote_and_context(store: FactStore) -> None:
    block, fact = seed(store)
    evidence = resolve(
        store, fact.fact_id, source_text={block.block_id: (block.char_start, block.text)}
    )
    assert evidence.state is EvidenceState.QUOTABLE
    assert evidence.quote == "插件计划周四上线"
    assert "插件计划周四上线" in evidence.context
    assert evidence.block_id == block.block_id


def test_tombstone_returns_notice_not_content(store: FactStore) -> None:
    """A deleted memory must stay visibly deleted, not silently absent."""
    block, fact = seed(store)
    reconcile_block(store, block_id=block.block_id, current_hash=None)
    evidence = resolve(store, fact.fact_id, source_text={})
    assert evidence.state is EvidenceState.DELETED
    assert evidence.statement == ""
    assert "已删除" in evidence.audit_note


def test_invalidated_fact_is_not_quotable(store: FactStore) -> None:
    block, fact = seed(store)
    reconcile_block(store, block_id=block.block_id, current_hash="edited")
    evidence = resolve(
        store, fact.fact_id, source_text={block.block_id: (block.char_start, block.text)}
    )
    assert evidence.state is EvidenceState.SOURCE_CHANGED
    assert not evidence.quotable


def test_missing_block_reports_source_changed(store: FactStore) -> None:
    block, fact = seed(store)
    evidence = resolve(store, fact.fact_id, source_text={})
    assert evidence.state is EvidenceState.SOURCE_CHANGED
    assert "已不存在" in evidence.audit_note


def test_unknown_fact_is_not_found(store: FactStore) -> None:
    assert resolve(store, "f_missing").state is EvidenceState.NOT_FOUND


def test_out_of_range_citation_is_reported(store: FactStore) -> None:
    block, fact = seed(store)
    evidence = resolve(store, fact.fact_id, source_text={block.block_id: "短"})
    assert evidence.state is EvidenceState.SOURCE_CHANGED


def test_citation_renders_location_and_quote(store: FactStore) -> None:
    block, fact = seed(store)
    evidence = resolve(
        store, fact.fact_id, source_text={block.block_id: (block.char_start, block.text)}
    )
    rendered = render_citation(evidence)
    assert "s.md#" in rendered and "插件计划周四上线" in rendered


def test_quotable_requires_the_block_offset(store: FactStore) -> None:
    """Citation offsets are file-absolute; slicing block text without the offset drifts."""
    block, fact = seed(store)
    evidence = resolve(store, fact.fact_id, source_text={block.block_id: block.text})
    assert evidence.state is EvidenceState.SOURCE_CHANGED


def test_citation_renders_state_for_hidden_evidence(store: FactStore) -> None:
    block, fact = seed(store)
    reconcile_block(store, block_id=block.block_id, current_hash=None)
    rendered = render_citation(resolve(store, fact.fact_id, source_text={}))
    assert "deleted" in rendered


# ---------------------------------------------------------------------- bench


def label(**overrides: object) -> Label:
    payload = {
        "statement": "插件计划周四上线",
        "sources": ("s1-t1-b0",),
        "fact_type": "plan",
        "attributed_to": "user",
        "subject": "插件",
        "predicate": "上线",
        "object": "周四",
    }
    payload.update(overrides)
    return Label(**payload)  # type: ignore[arg-type]


def prediction(**overrides: object) -> Prediction:
    payload = {
        "statement": "插件计划周四上线",
        "sources": ("s1-t1-b0",),
        "fact_type": "plan",
        "attributed_to": "user",
        "subject": "插件",
        "predicate": "上线",
        "object": "周四",
    }
    payload.update(overrides)
    return Prediction(**payload)  # type: ignore[arg-type]


def test_perfect_run_passes_every_gate() -> None:
    report = score(labels=[label()], predictions=[prediction()])
    assert report.precision == 1.0
    assert report.recall == 1.0
    assert report.passed


def test_paraphrase_matches_by_slot_not_by_text() -> None:
    report = score(
        labels=[label(statement="插件会在周四上线")],
        predictions=[prediction(statement="插件上线时间是周四")],
    )
    assert report.true_positives == 1
    assert report.precision == 1.0


def test_different_slot_is_a_miss_and_a_false_positive() -> None:
    report = score(labels=[label()], predictions=[prediction(object="周五")])
    assert report.true_positives == 0
    assert report.false_positives == 1
    assert report.false_negatives == 1


def test_one_prediction_cannot_satisfy_two_labels() -> None:
    """Otherwise a model that over-produces paraphrases would inflate precision."""
    report = score(
        labels=[label(), label(statement="插件计划周四上线（重复标注）")],
        predictions=[prediction()],
    )
    assert report.true_positives == 1
    assert report.false_negatives == 1


def test_debatable_labels_leave_the_denominator() -> None:
    report = score(
        labels=[label(), label(ambiguity="debatable", subject="别的东西")],
        predictions=[prediction()],
    )
    assert report.debatable_excluded == 1
    assert report.precision == 1.0
    assert report.recall == 1.0


def test_precision_gate_is_enforced() -> None:
    """One correct hit against two spurious facts is 1/3 precision, below the gate."""
    report = score(
        labels=[label(subject="插件", predicate="上线", object="周四")],
        predictions=[
            prediction(subject="插件", predicate="上线", object="周四"),
            prediction(statement="噪声一", subject="噪声", predicate="是", object="一"),
            prediction(statement="噪声二", subject="噪声", predicate="是", object="二"),
        ],
    )
    assert report.precision == pytest.approx(1 / 3)
    assert not report.gates()["precision"]
    assert not report.passed


def test_missing_provenance_fails_the_gate() -> None:
    report = score(labels=[label()], predictions=[prediction(sources=())])
    assert report.provenance_coverage == 0.0
    assert not report.passed


def test_slot_coverage_counts_slotless_predictions() -> None:
    report = score(
        labels=[label()],
        predictions=[prediction(subject="", predicate="", object="")],
    )
    assert report.slot_coverage == 0.0
    assert not report.passed


def test_attribution_accuracy_is_measured_on_hits() -> None:
    report = score(labels=[label()], predictions=[prediction(attributed_to="agent")])
    assert report.attribution_checked == 1
    assert report.attribution_accuracy == 0.0
    assert not report.passed


def test_contradiction_recall_is_order_insensitive() -> None:
    report = score(
        labels=[label(), label(object="周五")],
        predictions=[prediction(), prediction(object="周五")],
        contradiction_pairs=[("a", "b")],
        found_contradictions={("b", "a")},
    )
    assert report.contradiction_recall == 1.0


def test_failure_types_are_broken_down() -> None:
    report = score(
        labels=[label(fact_type="blocker"), label(fact_type="plan", object="周五")],
        predictions=[],
    )
    assert report.failures()["missed:blocker"] == 1
    assert report.failures()["missed:plan"] == 1


def test_report_serialises_to_the_documented_shape(tmp_path) -> None:
    report = score(
        labels=[label()],
        predictions=[prediction()],
        eval_set="eval-v0",
        extractor_version="0.1.3",
        prompt_version="extract_v1",
        model="side-model",
        sessions=1,
    )
    target = report.write(tmp_path / "reports" / "0.1.3.json")
    payload = json.loads(target.read_text(encoding="utf-8"))
    for key in (
        "eval_set",
        "extractor_version",
        "prompt_version",
        "model",
        "precision",
        "recall",
        "provenance_coverage",
        "slot_coverage",
        "attribution_accuracy",
        "contradiction_recall",
        "debatable_excluded",
        "failures_by_type",
    ):
        assert key in payload
    assert payload["passed"] is True


def test_eval_set_loads_labels_and_pairs(tmp_path) -> None:
    path = tmp_path / "eval-v0.json"
    path.write_text(
        json.dumps(
            {
                "labels": [
                    {
                        "statement": "插件计划周四上线",
                        "sources": ["s1-t1-b0"],
                        "fact_type": "plan",
                        "attributed_to": "user",
                        "subject": "插件",
                        "predicate": "上线",
                        "object": "周四",
                    }
                ],
                "contradiction_pairs": [["a", "b"]],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    labels, pairs = load_eval_set(path)
    assert len(labels) == 1
    assert pairs == [("a", "b")]


def test_eval_set_rejects_labels_without_sources(tmp_path) -> None:
    """A label nobody can point at is a labelling defect, not a data point."""
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps({"labels": [{"statement": "无来源", "sources": []}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_eval_set(path)