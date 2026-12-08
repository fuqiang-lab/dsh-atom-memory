"""Evaluation harness for the extraction gate (P0a).

The eval set is the only thing that makes "extraction quality" a number instead of an
opinion, so the harness has to be stricter than the thing it measures:

* a label without provenance is a bad label, and is counted as such rather than
  quietly dropped;
* ``debatable`` labels leave the precision denominator, which is the only way the gate
  stays honest when annotators disagree with each other;
* failures are counted by type, because "precision fell 2 points" gives nobody a next
  action while "negation: 4, hypothetical: 7" does.

The harness judges by slots, not by string equality: two phrasings of the same claim
are a match, two different claims that share a phrasing are not.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ams.dedup import normalize_slot

# The gate from docs/评估集规范.md. Recall is observed, not gated: low recall with
# high precision is acceptable, the reverse is not.
PRECISION_GATE = 0.75
SLOT_COVERAGE_GATE = 0.80
ATTRIBUTION_GATE = 0.90
CONTRADICTION_GATE = 0.70


@dataclass(frozen=True, slots=True)
class Label:
    """One annotated fact in the eval set."""

    statement: str
    sources: tuple[str, ...]
    fact_type: str
    attributed_to: str
    subject: str = ""
    predicate: str = ""
    object: str = ""
    ambiguity: str = "clear"

    @property
    def counts_toward_precision(self) -> bool:
        return self.ambiguity != "debatable"

    @property
    def slot_key(self) -> tuple[str, str, str]:
        return (
            normalize_slot(self.subject),
            normalize_slot(self.predicate),
            normalize_slot(self.object),
        )


@dataclass(frozen=True, slots=True)
class Prediction:
    """One fact the extractor produced."""

    statement: str
    sources: tuple[str, ...]
    fact_type: str
    attributed_to: str
    subject: str = ""
    predicate: str = ""
    object: str = ""
    block_id: str = ""

    @property
    def slot_key(self) -> tuple[str, str, str]:
        return (
            normalize_slot(self.subject),
            normalize_slot(self.predicate),
            normalize_slot(self.object),
        )


@dataclass
class ScoreReport:
    eval_set: str
    extractor_version: str
    prompt_version: str
    model: str
    sessions: int = 0
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    debatable_excluded: int = 0
    provenance_covered: int = 0
    active_facts: int = 0
    slots_filled: int = 0
    attribution_correct: int = 0
    attribution_checked: int = 0
    contradiction_expected: int = 0
    contradiction_found: int = 0
    failures_by_type: Counter = field(default_factory=Counter)

    @property
    def precision(self) -> float:
        denominator = self.true_positives + self.false_positives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.true_positives + self.false_negatives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def provenance_coverage(self) -> float:
        return self.provenance_covered / self.active_facts if self.active_facts else 1.0

    @property
    def slot_coverage(self) -> float:
        return self.slots_filled / self.active_facts if self.active_facts else 0.0

    @property
    def attribution_accuracy(self) -> float:
        return (
            self.attribution_correct / self.attribution_checked
            if self.attribution_checked
            else 1.0
        )

    @property
    def contradiction_recall(self) -> float:
        return (
            self.contradiction_found / self.contradiction_expected
            if self.contradiction_expected
            else 1.0
        )

    def failures(self) -> dict[str, int]:
        return dict(self.failures_by_type.most_common())

    def gates(self) -> dict[str, bool]:
        return {
            "precision": self.precision >= PRECISION_GATE,
            "provenance_coverage": self.provenance_coverage >= 1.0,
            "slot_coverage": self.slot_coverage >= SLOT_COVERAGE_GATE,
            "attribution_accuracy": self.attribution_accuracy >= ATTRIBUTION_GATE,
            "contradiction_recall": self.contradiction_recall >= CONTRADICTION_GATE,
        }

    @property
    def passed(self) -> bool:
        return all(self.gates().values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_set": self.eval_set,
            "extractor_version": self.extractor_version,
            "prompt_version": self.prompt_version,
            "model": self.model,
            "sessions": self.sessions,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "provenance_coverage": round(self.provenance_coverage, 4),
            "slot_coverage": round(self.slot_coverage, 4),
            "attribution_accuracy": round(self.attribution_accuracy, 4),
            "contradiction_recall": round(self.contradiction_recall, 4),
            "debatable_excluded": self.debatable_excluded,
            "failures_by_type": self.failures(),
            "gates": self.gates(),
            "passed": self.passed,
            "counts": {
                "true_positives": self.true_positives,
                "false_positives": self.false_positives,
                "false_negatives": self.false_negatives,
            },
        }

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return target


def _match(prediction: Prediction, label: Label) -> bool:
    """A prediction matches a label when the slots agree, or when slots are absent on
    both sides and the normalised statements agree.

    Slot agreement is the primary test because that is what the dedup key uses: a
    prediction that differs on a slot would have become a *different* fact in the
    store, so counting it as a hit would overstate precision.
    """
    if label.slot_key != ("", "", "") and prediction.slot_key == label.slot_key:
        return True
    if prediction.slot_key == ("", "", "") and label.slot_key == ("", "", ""):
        return normalize_slot(prediction.statement) == normalize_slot(label.statement)
    return False


def score(
    *,
    labels: list[Label],
    predictions: list[Prediction],
    eval_set: str = "eval-v0",
    extractor_version: str = "",
    prompt_version: str = "",
    model: str = "",
    sessions: int = 0,
    contradiction_pairs: list[tuple[str, str]] | None = None,
    found_contradictions: set[tuple[str, str]] | None = None,
) -> ScoreReport:
    """Score one extraction run against its labels.

    Matching is one-to-one: a single prediction cannot satisfy two labels, otherwise a
    model that over-produces paraphrases would inflate precision.
    """
    report = ScoreReport(
        eval_set=eval_set,
        extractor_version=extractor_version,
        prompt_version=prompt_version,
        model=model,
        sessions=sessions,
    )

    scorable = [label for label in labels if label.counts_toward_precision]
    report.debatable_excluded = len(labels) - len(scorable)

    unmatched_predictions = list(predictions)
    for label in scorable:
        hit = next((p for p in unmatched_predictions if _match(p, label)), None)
        if hit is None:
            report.false_negatives += 1
            report.failures_by_type[f"missed:{label.fact_type}"] += 1
            continue
        unmatched_predictions.remove(hit)
        report.true_positives += 1

    report.false_positives = len(unmatched_predictions)
    for prediction in unmatched_predictions:
        report.failures_by_type["spurious"] += 1

    report.active_facts = len(predictions)
    report.provenance_covered = sum(1 for p in predictions if p.sources)
    report.slots_filled = sum(1 for p in predictions if p.slot_key != ("", "", ""))
    report.attribution_checked = report.true_positives
    label_by_slot = {label.slot_key: label for label in scorable}
    for prediction in predictions:
        label = label_by_slot.get(prediction.slot_key)
        if label is not None and prediction.attributed_to == label.attributed_to:
            report.attribution_correct += 1

    if contradiction_pairs:
        found = found_contradictions or set()
        report.contradiction_expected = len(contradiction_pairs)
        report.contradiction_found = len(
            {frozenset(pair) for pair in contradiction_pairs}
            & {frozenset(pair) for pair in found}
        )

    return report


def load_eval_set(path: str | Path) -> tuple[list[Label], list[tuple[str, str]]]:
    """Read a frozen eval set.

    Format: ``{"labels": [...], "contradiction_pairs": [["a","b"]]}``. Labels without
    sources are a labelling defect, so they are rejected at load time rather than
    silently scored.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    labels: list[Label] = []
    for index, item in enumerate(payload.get("labels", [])):
        sources = tuple(item.get("sources", ()))
        if not sources:
            raise ValueError(f"label #{index} has no sources: {item.get('statement')!r}")
        labels.append(
            Label(
                statement=item["statement"],
                sources=sources,
                fact_type=item.get("fact_type", "discussion"),
                attributed_to=item.get("attributed_to", "agent"),
                subject=item.get("subject", ""),
                predicate=item.get("predicate", ""),
                object=item.get("object", ""),
                ambiguity=item.get("ambiguity", "clear"),
            )
        )
    pairs = [tuple(pair) for pair in payload.get("contradiction_pairs", [])]
    return labels, pairs