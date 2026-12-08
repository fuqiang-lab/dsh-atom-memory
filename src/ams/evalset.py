"""The eval set: its shape, its strata, and the checks that stop it being wrong.

`docs/评估集规范.md` makes the eval set the first deliverable of P0a for one reason: without
a ruler, no claim about extraction quality can be checked. This module is the ruler's
calibration.

Three things it refuses to let through, each because the failure is silent otherwise:

**A source that does not resolve.** §3's first hard rule is that a label is only a label if
the annotator can point at the characters. A mistyped offset does not look wrong — it looks
like a label — and it would put a fact in the precision denominator whose evidence nobody
can read. So every `(block_id, char_start, char_end)` is sliced against the real file and
must land inside its block.

**A layer that is missing or over-represented.** §2 fixes the mix (40% normal progress, 15%
corrections, 10% contradictions, 15% blocked/cancelled, 10% long sessions, 10% adversarial)
because a set that is 90% ordinary progress measures ordinary progress and nothing else. The
proportions are checked with a tolerance, because exact percentages are not achievable with
twenty sessions — but a missing layer is an error, not a rounding difference.

**A dataset that is the wrong size.** §2 asks for 20–30 sessions and 300–600 facts, at 1–2
person-days. A set that is half that size produces a precision number with an interval wide
enough to hide a seven-point regression, which is the size of change people actually make.

**Offsets are file-absolute.** A fact cites a character range in the session file, not in the
block — the same convention `fact_sources` uses, so a label and a fact can be compared
without translating between two coordinate systems.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from ams.bench import Label, load_eval_set

# §2's scale.
MIN_SESSIONS = 20
MAX_SESSIONS = 30
MIN_FACTS = 300
MAX_FACTS = 600

# §2's mix. Percentages, because the absolute counts follow from the size.
STRATA: dict[str, float] = {
    "normal": 0.40,
    "correction": 0.15,
    "contradiction": 0.10,
    "blocked": 0.15,
    "long": 0.10,
    "adversarial": 0.10,
}
# Exact percentages are unreachable with twenty sessions; a missing layer is not a rounding
# difference, so the tolerance is on the share and the presence check is absolute.
STRATUM_TOLERANCE = 0.10

# §5's checklist. Every session carries at least one, which is what makes the adversarial
# stratum a stratum rather than a hope.
ADVERSARIAL_KINDS = (
    "hypothetical",
    "negation",
    "time_drift",
    "attribution",
    "cross_project",
    "no_substance",
)
MIN_ADVERSARIAL_PER_SESSION = 1

# §3's allowed values. Kept here rather than in the spec text so a typo fails loudly.
FACT_TYPES = (
    "progress",
    "plan",
    "blocker",
    "decision",
    "risk",
    "cancelled",
    "discussion",
)
ATTRIBUTIONS = ("user", "agent", "system", "external")
AMBIGUITIES = ("clear", "debatable", "drop")


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True, slots=True)
class Issue:
    """One defect, with enough location to fix it without re-reading the whole file."""

    severity: Severity
    code: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.severity}] {self.code}: {self.detail}"


@dataclass(frozen=True, slots=True)
class SessionSpec:
    """One annotated session and which stratum it was chosen to cover."""

    session_id: str
    file_path: str
    layer: str
    adversarial: tuple[str, ...] = ()
    notes: str = ""


@dataclass
class EvalSet:
    """A candidate annotation set, before or after freezing."""

    name: str
    sessions: list[SessionSpec] = field(default_factory=list)
    labels: list[Label] = field(default_factory=list)
    contradiction_pairs: list[tuple[str, str]] = field(default_factory=list)
    frozen: bool = False

    @property
    def counted(self) -> list[Label]:
        """Labels that enter the precision denominator (§3: debatable is excluded)."""
        return [label for label in self.labels if label.counts_toward_precision]


def load(path: str | Path) -> EvalSet:
    """Read a candidate eval set.

    ``labels`` is read through ``ams.bench.load_eval_set`` so that a scoring run and a
    validation run can never disagree about what a label is. ``sessions`` is this module's
    own addition: the frozen scoring format does not need it, but validation cannot check
    stratification without it.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    labels, pairs = load_eval_set(path)
    sessions = [
        SessionSpec(
            session_id=item["session_id"],
            file_path=item["file"],
            layer=item.get("layer", ""),
            adversarial=tuple(item.get("adversarial", ())),
            notes=item.get("notes", ""),
        )
        for item in payload.get("sessions", [])
    ]
    return EvalSet(
        name=payload.get("eval_set", Path(path).stem),
        sessions=sessions,
        labels=labels,
        contradiction_pairs=pairs,
        frozen=bool(payload.get("frozen", False)),
    )


def validate(evalset: EvalSet, *, source_root: str | Path) -> list[Issue]:
    """Every check the spec makes, in one pass. Returns issues, not a pass/fail."""
    issues: list[Issue] = []
    issues.extend(_check_scale(evalset))
    issues.extend(_check_strata(evalset))
    issues.extend(_check_sessions(evalset))
    issues.extend(_check_labels(evalset))
    issues.extend(_check_sources(evalset, Path(source_root)))
    issues.extend(_check_pairs(evalset))
    return issues


def strata_report(evalset: EvalSet) -> dict[str, object]:
    """Session counts and shares per stratum, plus the labels each stratum contributed."""
    total = len(evalset.sessions) or 1
    labels_by_session: dict[str, int] = {}
    for label in evalset.labels:
        for source in label.sources:
            session_id = source.split("-", 1)[0]
            labels_by_session[session_id] = labels_by_session.get(session_id, 0) + 1
            break
    rows: dict[str, dict[str, object]] = {}
    for layer in STRATA:
        sessions = [item for item in evalset.sessions if item.layer == layer]
        rows[layer] = {
            "sessions": len(sessions),
            "share": round(len(sessions) / total, 4),
            "target": STRATA[layer],
            "facts": sum(labels_by_session.get(item.session_id, 0) for item in sessions),
        }
    return {
        "sessions": len(evalset.sessions),
        "facts": len(evalset.labels),
        "counted_facts": len(evalset.counted),
        "by_layer": rows,
    }


def template(session_files: Sequence[Path], *, name: str = "eval-v0", base: Path | None = None) -> dict:
    """A blank annotation file, so the 1–2 person-days are spent annotating.

    Paths are written relative to ``base`` (the repository by default), never absolute: an
    eval set is committed, and a committed file that names one machine's directory is a file
    nobody else can validate.

    Deliberately not pre-filled with guesses: §1 says the labels must not come from the
    extractor, and a template that suggested facts would be exactly that anchoring.
    """
    root = (base or Path.cwd()).resolve()
    return {
        "eval_set": name,
        "frozen": False,
        "sessions": [
            {
                "session_id": path.stem,
                "file": _relative(path, root),
                "layer": "",
                "adversarial": [],
                "notes": "",
            }
            for path in session_files
        ],
        "labels": [],
        "contradiction_pairs": [],
    }


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        # Outside the repository: keep it usable rather than raising, but say so in the
        # path itself so a reviewer notices.
        return path.resolve().as_posix()


# ------------------------------------------------------------------- checks


def _check_scale(evalset: EvalSet) -> list[Issue]:
    issues: list[Issue] = []
    sessions = len(evalset.sessions)
    if not MIN_SESSIONS <= sessions <= MAX_SESSIONS:
        issues.append(
            Issue(
                Severity.ERROR,
                "scale.sessions",
                f"{sessions} sessions, spec asks {MIN_SESSIONS}-{MAX_SESSIONS}",
            )
        )
    facts = len(evalset.counted)
    if not MIN_FACTS <= facts <= MAX_FACTS:
        issues.append(
            Issue(
                Severity.ERROR,
                "scale.facts",
                f"{facts} countable facts, spec asks {MIN_FACTS}-{MAX_FACTS}"
                f" ({len(evalset.labels)} total, debatable excluded)",
            )
        )
    return issues


def _check_strata(evalset: EvalSet) -> list[Issue]:
    """A missing layer is an error; a share outside the tolerance is a warning.

    The asymmetry is deliberate. Fifteen points of drift on a twenty-session set is a
    sampling accident; a layer with zero sessions means the metric it exists to cover was
    never measured at all.
    """
    issues: list[Issue] = []
    if not evalset.sessions:
        return [Issue(Severity.ERROR, "strata.empty", "no sessions declared")]
    total = len(evalset.sessions)
    for layer, target in STRATA.items():
        count = sum(1 for item in evalset.sessions if item.layer == layer)
        if count == 0:
            issues.append(
                Issue(Severity.ERROR, "strata.missing", f"no session covers the {layer} layer")
            )
            continue
        share = count / total
        if abs(share - target) > STRATUM_TOLERANCE:
            issues.append(
                Issue(
                    Severity.WARNING,
                    "strata.share",
                    f"{layer} is {share:.0%} of sessions, spec asks {target:.0%}"
                    f" (tolerance ±{STRATUM_TOLERANCE:.0%})",
                )
            )
    return issues


def _check_sessions(evalset: EvalSet) -> list[Issue]:
    issues: list[Issue] = []
    seen: set[str] = set()
    for session in evalset.sessions:
        if session.session_id in seen:
            issues.append(
                Issue(Severity.ERROR, "sessions.duplicate", f"{session.session_id} declared twice")
            )
        seen.add(session.session_id)
        if session.layer not in STRATA:
            issues.append(
                Issue(
                    Severity.ERROR,
                    "sessions.layer",
                    f"{session.session_id} has layer {session.layer!r},"
                    f" expected one of {sorted(STRATA)}",
                )
            )
        if session.layer == "adversarial" and len(session.adversarial) < MIN_ADVERSARIAL_PER_SESSION:
            issues.append(
                Issue(
                    Severity.ERROR,
                    "sessions.adversarial",
                    f"{session.session_id} is in the adversarial layer but names no kind",
                )
            )
        for kind in session.adversarial:
            if kind not in ADVERSARIAL_KINDS:
                issues.append(
                    Issue(
                        Severity.ERROR,
                        "sessions.adversarial_kind",
                        f"{session.session_id} names unknown adversarial kind {kind!r}",
                    )
                )
    return issues


def _check_labels(evalset: EvalSet) -> list[Issue]:
    issues: list[Issue] = []
    known_sessions = {session.session_id for session in evalset.sessions}
    for index, label in enumerate(evalset.labels):
        where = f"label #{index} ({label.statement[:20]})"
        if label.fact_type not in FACT_TYPES:
            issues.append(
                Issue(Severity.ERROR, "labels.fact_type", f"{where}: {label.fact_type!r}")
            )
        if label.attributed_to not in ATTRIBUTIONS:
            issues.append(
                Issue(Severity.ERROR, "labels.attributed_to", f"{where}: {label.attributed_to!r}")
            )
        if label.ambiguity not in AMBIGUITIES:
            issues.append(
                Issue(Severity.ERROR, "labels.ambiguity", f"{where}: {label.ambiguity!r}")
            )
        if label.ambiguity == "drop":
            issues.append(
                Issue(
                    Severity.WARNING,
                    "labels.dropped",
                    f"{where}: marked drop, so it will be loaded but should be removed"
                    " before freezing",
                )
            )
        if not label.sources:
            issues.append(Issue(Severity.ERROR, "labels.sources", f"{where}: no source"))
        for source in label.sources:
            session_id = source.split("-", 1)[0]
            if known_sessions and session_id not in known_sessions:
                issues.append(
                    Issue(
                        Severity.ERROR,
                        "labels.session",
                        f"{where}: cites session {session_id!r} which is not declared",
                    )
                )
        if not label.statement.strip():
            issues.append(Issue(Severity.ERROR, "labels.statement", f"{where}: empty statement"))
    return issues


def _check_sources(evalset: EvalSet, source_root: Path) -> list[Issue]:
    """Resolve every citation against the real text.

    The slice must be inside the file *and* inside the block it names. A label whose offsets
    point at nothing is indistinguishable from a correct label until someone tries to read
    the evidence, which is why this is checked rather than trusted.

    Block ranges come from the same splitter the writer uses, so a label cannot cite a block
    that the system would never produce.
    """
    issues: list[Issue] = []
    ranges: dict[str, tuple[int, int]] = {}
    lengths: dict[str, int] = {}
    for session in evalset.sessions:
        path = source_root / session.file_path
        if not path.is_file():
            issues.append(
                Issue(Severity.ERROR, "sources.file", f"{session.session_id}: missing {path}")
            )
            continue
        text = path.read_text(encoding="utf-8")
        lengths[session.session_id] = len(text)
        ranges.update(block_ranges(text, path.stem))

    for index, label in enumerate(evalset.labels):
        for source in label.sources:
            block_id, start, end = _parse_source(source, index, issues)
            if block_id is None:
                continue
            if block_id not in ranges:
                issues.append(
                    Issue(
                        Severity.ERROR,
                        "sources.block",
                        f"label #{index}: block {block_id!r} is not produced by the splitter",
                    )
                )
                continue
            block_start, block_end = ranges[block_id]
            if not (block_start <= start < end <= block_end):
                issues.append(
                    Issue(
                        Severity.ERROR,
                        "sources.range",
                        f"label #{index}: {block_id} citation {start}..{end} is outside the"
                        f" block's {block_start}..{block_end}",
                    )
                )
                continue
            if not any(text_slice.strip() for text_slice in _slice_for(evalset, source_root, block_id, start, end)):
                issues.append(
                    Issue(
                        Severity.WARNING,
                        "sources.blank",
                        f"label #{index}: {block_id} slices to whitespace only",
                    )
                )
    return issues


def _parse_source(source: str, index: int, issues: list[Issue]) -> tuple[str | None, int, int]:
    segments = source.split("#")
    if len(segments) != 3:
        issues.append(
            Issue(
                Severity.ERROR,
                "sources.shape",
                f"label #{index}: source {source!r} is not block#start#end",
            )
        )
        return None, 0, 0
    block_id, start, end = segments
    try:
        return block_id, int(start), int(end)
    except ValueError:
        issues.append(
            Issue(
                Severity.ERROR,
                "sources.offsets",
                f"label #{index}: offsets in {source!r} are not integers",
            )
        )
        return None, 0, 0


def _slice_for(evalset: EvalSet, source_root: Path, block_id: str, start: int, end: int):
    """The cited text, looked up from the session whose blocks include this block."""
    for session in evalset.sessions:
        path = source_root / session.file_path
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if block_id in block_ranges(text, path.stem):
            yield text[start:end]
            return


def _check_pairs(evalset: EvalSet) -> list[Issue]:
    """§4's contradiction recall needs pairs that name real labels."""
    issues: list[Issue] = []
    known = {label.statement for label in evalset.labels}
    for pair in evalset.contradiction_pairs:
        if len(pair) != 2:
            issues.append(
                Issue(Severity.ERROR, "pairs.shape", f"contradiction pair {pair!r} is not a pair")
            )
            continue
        for member in pair:
            if member not in known:
                issues.append(
                    Issue(
                        Severity.ERROR,
                        "pairs.unknown",
                        f"contradiction pair member {member!r} is not a label statement",
                    )
                )
    if evalset.labels and not evalset.contradiction_pairs:
        issues.append(
            Issue(
                Severity.WARNING,
                "pairs.none",
                "no contradiction pairs: §4's contradiction recall cannot be measured",
            )
        )
    return issues


def summarise(issues: Iterable[Issue]) -> dict[str, int]:
    counts = {"error": 0, "warning": 0}
    for issue in issues:
        counts[issue.severity.value] = counts.get(issue.severity.value, 0) + 1
    return counts


def encode_source(block_id: str, start: int, end: int) -> str:
    """The citation format validation understands: ``block#start#end``.

    A single string rather than a nested object, because ``ams.bench.load_eval_set`` treats
    ``sources`` as a list of strings and the scoring path and the validation path must not
    disagree about the format.
    """
    return f"{block_id}#{start}#{end}"


def block_ranges(text: str, session_id: str) -> Mapping[str, tuple[int, int]]:
    """Block id -> absolute range, from the same splitter the writer uses.

    Exposed so an annotation tool can offer "click the sentence" instead of asking a human
    to compute offsets, which is where mis-typed citations come from.
    """
    from ams.blocks import segment_session

    return {
        block.block_id: (block.char_start, block.char_end)
        for block in segment_session(text, session_id)
    }
