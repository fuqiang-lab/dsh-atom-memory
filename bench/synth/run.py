"""End-to-end run over the synthetic corpus.

The oracle here is the corpus itself, not a model: the generator recorded exactly where
each sentence landed, so every assertion below is a structural check with a known
answer. What this run *cannot* tell you is extraction precision or recall — see the
docstring in ``bench/synth/generate.py`` for why, and ``docs/合成语料说明.md`` for what
the numbers below may and may not be used for.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ams.bench import Label, Prediction, ScoreReport, score  # noqa: E402
from ams.blocks import Block, segment_session  # noqa: E402
from ams.config import LlmConfig  # noqa: E402
from ams.dedup import SlotKey  # noqa: E402
from ams.evidence import EvidenceState, resolve  # noqa: E402
from ams.extract import Extractor, locate_quote  # noqa: E402
from ams.llm import SideLlmClient  # noqa: E402
from ams.models.fact import AttributedTo, FactType  # noqa: E402
from ams.provenance import BlockState, reconcile_block, provenance_metrics  # noqa: E402
from ams.store import FactStore, build_fact  # noqa: E402
from ams.storage.db import open_database  # noqa: E402
from bench.synth.generate import (  # noqa: E402
    CORPUS_VERSION,
    Kind,
    RenderedSession,
    build_corpus,
    export,
)

DEFAULT_DATA = Path(__file__).resolve().parent / "data"


# ------------------------------------------------------------------ the oracle


def oracle_extract(session: RenderedSession, store: FactStore) -> list[dict[str, object]]:
    """Write every seeded fact straight from the oracle, bypassing the model.

    This is the "perfect extractor" arm: it isolates the pipeline's own correctness
    (anchoring, dedup, contradiction, state) from model quality. If this arm shows a
    defect, the defect is in our code, not in a prompt.
    """
    from ams.models.fact import FactSource

    outcomes: list[dict[str, object]] = []
    text = session.text
    blocks = segment_session(text, session.session_id, file_path=session.source_path)
    by_id = {b.block_id: b for b in blocks}

    for fact in session.facts:
        if fact.kind is Kind.ACK:
            continue
        anchor = session.anchors.get(fact.fact_id)
        if anchor is None:
            continue
        block_id, start, end = anchor
        block = by_id[block_id]
        predicate = fact.predicate_template.format(
            day=fact.day, o=fact.object, n=fact.object
        )
        attributed = AttributedTo.AGENT if fact.attributed_to == "agent" else AttributedTo.USER
        fact_type = FactType(fact.fact_type) if fact.fact_type else FactType.DISCUSSION

        record = build_fact(
            statement=text[start:end].rstrip("。"),
            sources=[
                FactSource(
                    file_path=session.source_path,
                    block_id=block_id,
                    block_hash=block.block_hash,
                    char_start=start,
                    char_end=end,
                )
            ],
            project_id=session.project_id,
            fact_type=fact_type,
            attributed_to=attributed,
            subject=fact.subject,
            predicate=predicate,
            object_=fact.object,
            valid_from=fact.valid_from or None,
            confidence=0.9,
        )
        result = store.add(record)
        outcomes.append(
            {
                "fact_id": fact.fact_id,
                "kind": fact.kind,
                "note": fact.note,
                "status": result.status,
                "stored_id": result.fact.fact_id,
                "contradiction_with": result.contradiction_with,
            }
        )
    return outcomes


# ------------------------------------------------------------- scenario runs


@dataclass
class PipelineReport:
    sessions: int = 0
    facts_seeded: int = 0
    facts_anchored: int = 0
    stored: int = 0
    merged: int = 0
    duplicates: int = 0
    contradictions: int = 0
    anchor_exact: int = 0
    anchor_missed: int = 0
    acknowledgements_skipped: int = 0
    problems: list[str] = field(default_factory=list)
    probe_outcomes: Counter = field(default_factory=Counter)


def run_oracle_pipeline(sessions: list[RenderedSession]) -> PipelineReport:
    """Run the whole pipeline with an oracle extractor."""
    db = open_database(":memory:")
    db.migrate()
    store = FactStore(db)
    report = PipelineReport(sessions=len(sessions))

    for session in sessions:
        report.facts_seeded += len(session.facts)
        report.facts_anchored += len(session.anchors)
        report.acknowledgements_skipped += session.acknowledgements
        for outcome in oracle_extract(session, store):
            report.stored += 1
            status = outcome["status"]
            if status == "inserted":
                pass
            elif status == "merged":
                report.merged += 1
            elif status == "duplicate":
                report.duplicates += 1
            elif status == "collided_contradiction":
                report.contradictions += 1
            report.probe_outcomes[f"{outcome['note'] or outcome['kind']}:{status}"] += 1

    report.anchor_exact, report.anchor_missed = _verify_anchor_precision(sessions, store, db)
    db.close()
    return report


def _verify_anchor_precision(sessions, store, db) -> tuple[int, int]:
    """Every stored fact's citation must point at exactly the sentence the oracle meant.

    Anchoring is the one thing a synthetic corpus measures *better* than a human one:
    the true offset is known exactly, so an off-by-one is a hard failure rather than a
    judgement call.
    """
    exact = 0
    missed = 0
    expected = {}
    for session in sessions:
        for fact_id, (block_id, start, end) in session.anchors.items():
            expected[(session.session_id, block_id, start, end)] = session.text[start:end]

    rows = db.connection.execute(
        "SELECT f.id, s.file_path, s.block_id, s.char_start, s.char_end"
        " FROM facts f JOIN fact_sources s ON s.fact_id = f.id ORDER BY s.seq"
    ).fetchall()
    seen: set[tuple[str, int, int]] = set()
    for row in rows:
        key = (row["file_path"], row["block_id"], row["char_start"], row["char_end"])
        # file_path carries the session directory but the block id is session-unique.
        match = next(
            (
                (sess_id, block_id, start, end)
                for (sess_id, block_id, start, end) in expected
                if block_id == row["block_id"]
                and start == row["char_start"]
                and end == row["char_end"]
            ),
            None,
        )
        if match is None:
            missed += 1
        elif match in seen:
            missed += 1
        else:
            seen.add(match)
            exact += 1
    return exact, missed


def _per_block_transport(answers_by_block: dict[str, list[dict[str, object]]], session):
    """A transport that answers with the facts belonging to the block it was asked about.

    The block id is recovered from the request payload, so the stand-in model sees
    exactly the input a real model would and answers only about it.
    """

    def transport(endpoint: str, body: dict, headers: dict) -> dict:
        user_content = ""
        for message in body.get("messages", []):
            if message.get("role") == "user":
                user_content = message.get("content", "")
        block_id = ""
        try:
            payload = json.loads(user_content)
            block_id = str(payload.get("block_id", ""))
        except (json.JSONDecodeError, AttributeError):
            pass
        answers = answers_by_block.get(block_id, [])
        return {
            "model": "oracle-standin",
            "choices": [
                {"message": {"content": json.dumps({"facts": answers}, ensure_ascii=False)}}
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }

    return transport


def run_model_arm(
    sessions: list[RenderedSession], *, limit: int | None = None
) -> tuple[ScoreReport, list[str]]:
    """Second arm: a deterministic stand-in 'model' that replays the oracle's answer.

    This is deliberately *not* a real LLM call. Its purpose is to exercise the
    extractor's own pipeline (quote location, filters, prompt plumbing) against a known
    correct answer, so the numbers isolate our code from model behaviour.
    """
    db = open_database(":memory:")
    db.migrate()
    store = FactStore(db)
    labels: list[Label] = []
    problems: list[str] = []

    taken = sessions if limit is None else sessions[:limit]
    for session in taken:
        blocks = segment_session(session.text, session.session_id, file_path=session.source_path)
        by_id = {b.block_id: b for b in blocks}

        # The stand-in model answers per block, with the answers whose anchor actually
        # lives in that block. Feeding the whole session's answers to every block would
        # make the quote unlocatable in all but one block and measure nothing but that.
        answers_by_block: dict[str, list[dict[str, object]]] = {b.block_id: [] for b in blocks}
        for fact in session.facts:
            if fact.kind is Kind.ACK:
                continue
            anchor = session.anchors.get(fact.fact_id)
            if anchor is None:
                continue
            block_id, start, end = anchor
            answers_by_block[block_id].append(
                {
                    "statement": session.text[start:end].rstrip("。"),
                    "quote": session.text[start:end],
                    "fact_type": fact.fact_type,
                    "attributed_to": fact.attributed_to,
                    "subject": fact.subject,
                    "predicate": fact.predicate_template.format(
                        day=fact.day, o=fact.object, n=fact.object
                    ),
                    "object": fact.object,
                    "valid_from": fact.valid_from or None,
                    "confidence": 0.9,
                }
            )

        llm = SideLlmClient(
            LlmConfig(side_llm_endpoint="http://side:1/v1", side_llm_model="oracle-standin"),
            transport=_per_block_transport(answers_by_block, session),
        )
        extractor = Extractor(llm, store)
        for block in blocks:
            report = extractor.extract_block(block, project_id=session.project_id)
            if report.rejected:
                for reason, count in report.rejected.items():
                    if reason in {"quote_not_found", "quote_out_of_bounds", "hypothetical_promoted"}:
                        problems.append(f"{session.session_id}/{block.block_id}: {reason} x{count}")

        for fact in session.facts:
            if fact.kind is Kind.ACK or fact.fact_id not in session.anchors:
                continue
            block_id, start, end = session.anchors[fact.fact_id]
            subject, predicate, object_ = fact.expected_slots
            labels.append(
                Label(
                    statement=session.text[start:end].rstrip("。"),
                    sources=(block_id,),
                    fact_type="discussion" if fact.kind is Kind.HYPOTHETICAL else fact.fact_type,
                    attributed_to=fact.attributed_to,
                    subject=subject,
                    predicate=predicate,
                    object=object_,
                    ambiguity="debatable" if fact.kind is Kind.HYPOTHETICAL else "clear",
                )
            )

    predictions = [
        Prediction(
            statement=fact.statement,
            sources=tuple(s.block_id for s in store.sources(fact.fact_id)),
            fact_type=str(fact.fact_type),
            attributed_to=str(fact.attributed_to),
            subject=fact.subject_norm,
            predicate=fact.predicate_norm,
            object=fact.object_norm,
        )
        for fact in (
            store.get(row[0])
            for row in db.connection.execute("SELECT id FROM facts ORDER BY recorded_at, id")
        )
        if fact is not None
    ]

    result = score(
        labels=labels,
        predictions=predictions,
        eval_set=CORPUS_VERSION,
        extractor_version="oracle-standin",
        prompt_version="extract_v1",
        model="oracle-standin",
        sessions=len(taken),
    )
    db.close()
    return result, problems


# ------------------------------------------------------------ scenario probes


def run_source_change_scenarios(sessions: list[RenderedSession]) -> dict[str, object]:
    """Append / in-place edit / delete, checked against the documented behaviour."""
    db = open_database(":memory:")
    db.migrate()
    store = FactStore(db)
    session = sessions[0]
    blocks = segment_session(session.text, session.session_id, file_path=session.source_path)
    by_id = {b.block_id: b for b in blocks}

    stored_facts = []
    for fact in session.facts:
        if fact.kind is Kind.ACK or fact.fact_id not in session.anchors:
            continue
        block_id, start, end = session.anchors[fact.fact_id]
        block = by_id[block_id]
        from ams.models.fact import FactSource

        record = build_fact(
            statement=session.text[start:end].rstrip("。"),
            sources=[
                FactSource(
                    file_path=session.source_path,
                    block_id=block_id,
                    block_hash=block.block_hash,
                    char_start=start,
                    char_end=end,
                )
            ],
            project_id=session.project_id,
            fact_type=FactType(fact.fact_type),
            attributed_to=AttributedTo.USER,
            subject=fact.subject,
            predicate=fact.predicate_template.format(day=fact.day, o=fact.object, n=fact.object),
            object_=fact.object,
            valid_from="2026-12-08T00:00:00Z",
        )
        stored_facts.append(store.add(record).fact)

    current = {b.block_id: BlockState(block_id=b.block_id, block_hash=b.block_hash) for b in blocks}
    baseline = provenance_metrics(store, current)

    target = blocks[0]
    result = reconcile_block(store, block_id=target.block_id, current_hash="edited-in-place")
    after_edit = provenance_metrics(
        store,
        {**current, target.block_id: BlockState(block_id=target.block_id, block_hash="edited-in-place")},
    )

    evidence_after_edit = resolve(
        store,
        stored_facts[0].fact_id,
        source_text={target.block_id: (target.char_start, target.text)},
    )

    deleted = reconcile_block(store, block_id=target.block_id, current_hash=None)
    evidence_after_delete = resolve(store, stored_facts[0].fact_id, source_text={})

    result_payload = {
        "facts": len(stored_facts),
        "baseline": baseline,
        "in_place_edit": {
            "action": str(result.action),
            "invalidated": len(result.invalidated),
            "metrics": after_edit,
            "evidence_state": str(evidence_after_edit.state),
        },
        "delete": {
            "action": str(deleted.action),
            "tombstoned": len(deleted.tombstoned),
            "evidence_state": str(evidence_after_delete.state),
            "statement_withheld": evidence_after_delete.statement == "",
        },
    }
    db.close()
    return result_payload


# ---------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    sessions = build_corpus(total=600, sessions=30)
    out_dir = DEFAULT_DATA
    files = export(sessions, out_dir)

    pipeline = run_oracle_pipeline(sessions)
    model_report, problems = run_model_arm(sessions)
    scenarios = run_source_change_scenarios(sessions)

    summary = {
        "corpus": CORPUS_VERSION,
        "kind": "synthetic",
        "counts_toward_gate": False,
        "sessions": pipeline.sessions,
        "facts_seeded": pipeline.facts_seeded,
        "facts_anchored": pipeline.facts_anchored,
        "acknowledgements_skipped": pipeline.acknowledgements_skipped,
        "oracle_arm": {
            "stored": pipeline.stored,
            "merged": pipeline.merged,
            "duplicates": pipeline.duplicates,
            "contradictions": pipeline.contradictions,
            "anchor_exact": pipeline.anchor_exact,
            "anchor_missed": pipeline.anchor_missed,
            "probe_outcomes": dict(pipeline.probe_outcomes.most_common()),
        },
        "model_arm": model_report.to_dict(),
        "model_arm_problems": problems[:20],
        "source_change": scenarios,
        "eval_set_path": str(files["eval_set"]),
    }
    report_path = out_dir / f"{CORPUS_VERSION}-report.json"
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())