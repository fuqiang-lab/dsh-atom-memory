"""Fact extraction through the side LLM (design G2/G1).

The extractor is the one place where model output becomes structured data, so it
carries three responsibilities:

* **Anchor** — every fact must resolve to a character range inside one of the blocks
  that were fed in. A fact whose quote cannot be located is dropped, not stored with
  a guessed offset; a wrong citation is worse than a missing fact because nothing
  downstream can detect it.
* **Normalise** — the model returns slots as free text; they are normalised here
  before they ever reach the dedup key.
* **Refuse** — hypotheticals, negations and meta-chatter are filtered before they
  reach the store, because the store has no way to tell them apart afterwards.

The prompt is versioned and the version is stamped on every fact it produces, so an
extraction quality regression can be attributed to a prompt change.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime

from ams.blocks import Block
from ams.llm import SideLlmClient
from ams.models.fact import AttributedTo, Fact, FactSource, FactType
from ams.store import FactStore, WriteResult, build_fact

logger = logging.getLogger(__name__)

EXTRACT_PROMPT_VERSION = "extract_v2"

SYSTEM_PROMPT = """You extract atomic facts from one conversation block.

Rules:
1. One fact per proposition. Split conjunctions; never merge two claims.
2. Every fact must be provable from the block text. Quote the exact substring that
   proves it in "quote".
3. Preserve conditions, negation and uncertainty in the statement. "不用 X" is a fact
   about not using X; it is never a fact about using X.
4. Hypotheticals ("如果…", "maybe", "might") are not facts. Emit them only with
   fact_type "discussion" and confidence below 0.4.
5. Fill subject / predicate / object with short normalised phrases. Use "" when the
   block genuinely does not say. Do not invent a subject.
6. attributed_to: "user" when the user asserts it, "agent" when the assistant
   asserts or infers it, "system" for tooling output.
7. output nothing for small talk, acknowledgements or restatements.
8. related_projects: other projects this block mentions in passing. The fact still
   belongs to the project being discussed; never restate it as a fact about them.

Return JSON only:
{"facts": [{"statement": str, "quote": str, "fact_type": str,
            "attributed_to": str, "subject": str, "predicate": str, "object": str,
            "valid_from": str|null, "confidence": float,
            "related_projects": [str]}]}

fact_type is one of: progress, plan, blocker, decision, risk, cancelled, discussion."""

_ACKNOWLEDGEMENTS = frozenset(
    {
        "好的", "好", "嗯", "行", "可以", "继续", "ok", "okay", "sure", "yes", "no",
        "谢谢", "thanks", "了解", "收到", "明白",
    }
)
_HYPOTHETICAL = re.compile(
    # A counterfactual marker: the claim is conditional on something that may not hold.
    # Bare hedges are deliberately excluded -- "可能受 X 影响" is an ordinary risk fact,
    # and rejecting it loses real assertions while catching nothing.
    r"(如果|假如|假设|要是|倘若|万一"
    r"|if\s+(?:we|you|it|they|I)\b"
    r"|would\s+(?:be|have)\b"
    r"|might\s+(?:be|have)\b)",
    re.IGNORECASE,
)
_HEDGE = re.compile(r"(可能|也许|或许|大概|maybe|might|probably|could)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Candidate:
    """A fact proposal before it is anchored and normalised."""

    statement: str
    quote: str
    fact_type: str = "discussion"
    attributed_to: str = "agent"
    subject: str = ""
    predicate: str = ""
    object: str = ""
    valid_from: str | None = None
    confidence: float = 0.5
    # §5's cross-project case: a session about project A that mentions B. The fact belongs to
    # A and the mention is recorded, never promoted into a second fact — the fence is part of
    # identity (G6), so the same statement in two projects is two facts, not one.
    related_projects: tuple[str, ...] = ()


@dataclass
class ExtractionReport:
    """What one block produced, and what was discarded and why.

    Rejections are counted by reason rather than logged and forgotten: the eval suite
    needs "why did precision drop" to be answerable without re-running the model.
    """

    block_id: str
    produced: int = 0
    stored: list[WriteResult] = field(default_factory=list)
    rejected: dict[str, int] = field(default_factory=dict)

    def reject(self, reason: str) -> None:
        self.rejected[reason] = self.rejected.get(reason, 0) + 1

    @property
    def stored_count(self) -> int:
        return len(self.stored)


def _classify_fact_type(raw: str) -> FactType:
    try:
        return FactType(raw.strip().lower())
    except ValueError:
        return FactType.DISCUSSION


def _classify_attribution(raw: str) -> AttributedTo:
    try:
        return AttributedTo(raw.strip().lower())
    except ValueError:
        return AttributedTo.AGENT


def _is_acknowledgement(text: str) -> bool:
    stripped = text.strip().strip("。.!！~～ ")
    return stripped.lower() in _ACKNOWLEDGEMENTS


def locate_quote(block: Block, quote: str) -> tuple[int, int] | None:
    """Find ``quote`` inside the block and return an absolute character range.

    Whitespace inside the quote is matched loosely because models reflow text; the
    returned range still indexes the original block exactly. A quote that cannot be
    found returns ``None`` — the caller drops the fact rather than citing the whole
    block, which would claim evidence the fact does not actually have.
    """
    quote = quote.strip()
    if not quote:
        return None
    direct = block.text.find(quote)
    if direct != -1:
        return block.char_start + direct, block.char_start + direct + len(quote)

    # Loosely: compare with all whitespace removed, then map back through offsets.
    stripped_chars: list[str] = []
    offsets: list[int] = []
    for index, char in enumerate(block.text):
        if not char.isspace():
            stripped_chars.append(char)
            offsets.append(index)
    haystack = "".join(stripped_chars)
    needle = re.sub(r"\s+", "", quote)
    if not needle:
        return None
    position = haystack.find(needle)
    if position == -1:
        return None
    start = offsets[position]
    end = offsets[position + len(needle) - 1] + 1
    return block.char_start + start, block.char_start + end


def _parse_candidates(payload: object) -> list[Candidate]:
    if not isinstance(payload, dict):
        return []
    raw_facts = payload.get("facts")
    if not isinstance(raw_facts, list):
        return []
    candidates: list[Candidate] = []
    for item in raw_facts:
        if not isinstance(item, dict):
            continue
        statement = str(item.get("statement", "")).strip()
        if not statement:
            continue
        confidence = item.get("confidence", 0.5)
        try:
            confidence_value = float(confidence)
        except (TypeError, ValueError):
            confidence_value = 0.5
        candidates.append(
            Candidate(
                statement=statement,
                quote=str(item.get("quote", "")).strip(),
                fact_type=str(item.get("fact_type", "discussion")),
                attributed_to=str(item.get("attributed_to", "agent")),
                subject=str(item.get("subject", "") or ""),
                predicate=str(item.get("predicate", "") or ""),
                object=str(item.get("object", "") or ""),
                valid_from=item.get("valid_from") or None,
                confidence=max(0.0, min(1.0, confidence_value)),
                related_projects=tuple(
                    str(name).strip()
                    for name in (item.get("related_projects") or ())
                    if str(name).strip()
                ),
            )
        )
    return candidates


class Extractor:
    """Turns blocks into stored facts through the side LLM."""

    def __init__(
        self,
        llm: SideLlmClient,
        store: FactStore,
        *,
        prompt_version: str = EXTRACT_PROMPT_VERSION,
        min_confidence: float = 0.3,
    ) -> None:
        self.llm = llm
        self.store = store
        self.prompt_version = prompt_version
        self.min_confidence = min_confidence

    def extract_block(
        self, block: Block, *, project_id: str, batch_id: str = ""
    ) -> ExtractionReport:
        """Extract and store facts from one block."""
        report = ExtractionReport(block_id=block.block_id)
        if _is_acknowledgement(block.text):
            report.reject("acknowledgement")
            return report

        payload = self.llm.complete_json(
            purpose="extract_facts",
            system=SYSTEM_PROMPT,
            user=self._render(block, project_id),
            prompt_version=self.prompt_version,
        )
        candidates = _parse_candidates(payload)
        report.produced = len(candidates)

        for candidate in candidates:
            fact = self._materialise(candidate, block, project_id, batch_id, report)
            if fact is None:
                continue
            report.stored.append(self.store.add(fact))
        return report

    def extract_blocks(
        self, blocks: list[Block], *, project_id: str, batch_id: str = ""
    ) -> list[ExtractionReport]:
        return [
            self.extract_block(block, project_id=project_id, batch_id=batch_id)
            for block in blocks
        ]

    # ------------------------------------------------------------- internals

    def _render(self, block: Block, project_id: str) -> str:
        return json.dumps(
            {
                "project_id": project_id,
                "block_id": block.block_id,
                "role": str(block.role),
                "round": block.round_index,
                "observed_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "text": block.text,
            },
            ensure_ascii=False,
            indent=2,
        )

    def _materialise(
        self,
        candidate: Candidate,
        block: Block,
        project_id: str,
        batch_id: str,
        report: ExtractionReport,
    ) -> Fact | None:
        fact_type = _classify_fact_type(candidate.fact_type)
        confidence = candidate.confidence

        if candidate.confidence < self.min_confidence:
            report.reject("low_confidence")
            return None

        if _HYPOTHETICAL.search(candidate.statement):
            # A counterfactual may still be recorded, but only as low-confidence
            # discussion: promoting it to plan or progress would let a rejected idea
            # drive the timeline.
            if fact_type is not FactType.DISCUSSION:
                report.reject("hypothetical_promoted")
                return None
            confidence = min(confidence, 0.35)
        elif _HEDGE.search(candidate.statement) and fact_type in {
            FactType.PLAN,
            FactType.PROGRESS,
        }:
            # A hedge on a dated claim ("可能周四上线") is not a counterfactual, so it is
            # kept -- but a plan nobody committed to must not be presented as one.
            confidence = min(confidence, 0.5)

        located = locate_quote(block, candidate.quote)
        if located is None:
            report.reject("quote_not_found")
            return None
        start, end = located
        if not (block.char_start <= start <= end <= block.char_end):
            report.reject("quote_out_of_bounds")
            return None

        source = FactSource(
            file_path=block.file_path,
            block_id=block.block_id,
            block_hash=block.block_hash,
            char_start=start,
            char_end=end,
            context_window=min(120, start - block.char_start),
        )
        return build_fact(
            statement=candidate.statement,
            sources=[source],
            project_id=project_id,
            fact_type=fact_type,
            attributed_to=_classify_attribution(candidate.attributed_to),
            subject=candidate.subject,
            predicate=candidate.predicate,
            object_=candidate.object,
            valid_from=candidate.valid_from,
            confidence=confidence,
            extractor_version=self.prompt_version,
            related_projects=tuple(
                name for name in candidate.related_projects if name != project_id
            ),
        )