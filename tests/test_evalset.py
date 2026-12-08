"""The eval set validator: `docs/评估集规范.md` made executable.

Every check here exists because its failure is silent. A mistyped offset still looks like a
label; a missing stratum still produces a precision number; a `debatable` entry left in the
countable set quietly moves the denominator. So each one gets a test that builds the defect
deliberately and asserts it is caught.

The positive case matters as much: a validator that rejects everything is as useless as one
that accepts everything.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ams.bench import Label
from ams.blocks import segment_session
from ams.evalset import (
    MAX_FACTS,
    MAX_SESSIONS,
    MIN_FACTS,
    MIN_SESSIONS,
    STRATA,
    EvalSet,
    Severity,
    SessionSpec,
    encode_source,
    load,
    strata_report,
    summarise,
    template,
    validate,
)

SOURCE = "结算任务有回归风险"


def _write_session(root: Path, session_id: str = "sess0001") -> tuple[Path, list]:
    text = (
        f"# Session {session_id}\n\nproject: p-billing\n\n## 轮次 1\n\n### User\n\n"
        f"{SOURCE}\n\n### User\n\n对账任务定于周二交付。\n"
    )
    path = root / "sessions" / f"{session_id}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path, segment_session(text, session_id, file_path=f"sessions/{session_id}.md")


def _label(blocks, *, index: int = 0, span: tuple[int, int] | None = None, **overrides) -> Label:
    block = blocks[index]
    start, end = span or (block.char_start, block.char_end)
    payload = {
        "statement": SOURCE,
        "sources": (encode_source(block.block_id, start, end),),
        "fact_type": "risk",
        "attributed_to": "user",
        "subject": "结算任务",
        "predicate": "状态",
        "object": "有回归风险",
    }
    payload.update(overrides)
    return Label(**payload)


def _set(labels: list[Label], sessions: list[SessionSpec]) -> EvalSet:
    return EvalSet(name="eval-test", sessions=sessions, labels=labels)


def _spread(sessions: int = MIN_SESSIONS) -> list[SessionSpec]:
    """One session per stratum as evenly as the counts allow (§2's mix)."""
    order = sorted(STRATA, key=lambda layer: -STRATA[layer])
    out: list[SessionSpec] = []
    for index in range(sessions):
        layer = order[index % len(order)]
        out.append(
            SessionSpec(
                session_id=f"sess{index:04d}",
                file_path=f"sessions/sess{index:04d}.md",
                layer=layer,
                adversarial=("negation",) if layer == "adversarial" else (),
            )
        )
    return out


# ---------------------------------------------------------------- the happy path


def test_a_compliant_set_has_no_errors(tmp_path: Path) -> None:
    """The positive case: a validator that rejects everything is as useless as one that
    accepts everything."""
    sessions = _spread()
    labels: list[Label] = []
    for session in sessions:
        text, blocks = _write_session(tmp_path, session.session_id)
        (tmp_path / session.file_path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / session.file_path).write_text(text.read_text(encoding="utf-8"), encoding="utf-8")
        # 15 facts per session and 20 sessions is §2's 300-countable minimum.
        for _ in range(15):
            labels.append(_label(blocks))
    evalset = EvalSet(name="eval-test", sessions=sessions, labels=labels)
    issues = validate(evalset, source_root=tmp_path)
    errors = [issue for issue in issues if issue.severity is Severity.ERROR]
    assert errors == [], [str(issue) for issue in errors]
    assert len(evalset.counted) == MIN_FACTS


def test_scale_is_reported_for_what_it_is(tmp_path: Path) -> None:
    path, blocks = _write_session(tmp_path)
    evalset = _set(
        [_label(blocks)] * 3,
        [SessionSpec(session_id="sess0001", file_path="sessions/sess0001.md", layer="normal")],
    )
    issues = validate(evalset, source_root=tmp_path)
    codes = {issue.code for issue in issues}
    assert "scale.sessions" in codes
    assert "scale.facts" in codes


# ------------------------------------------------------------- the silent failures


def test_a_mistyped_offset_is_caught(tmp_path: Path) -> None:
    path, blocks = _write_session(tmp_path)
    block = blocks[0]
    bad = _label(blocks, span=(block.char_start - 5, block.char_end - 5))
    evalset = _set([bad], [SessionSpec("sess0001", "sessions/sess0001.md", "normal")])
    issues = validate(evalset, source_root=tmp_path)
    assert any(issue.code == "sources.range" for issue in issues), [str(i) for i in issues]


def test_a_citation_outside_the_block_is_caught(tmp_path: Path) -> None:
    """Inside the file is not enough: it has to be inside the block it names."""
    path, blocks = _write_session(tmp_path)
    first = blocks[0]
    straddling = _label(blocks, span=(first.char_start, first.char_end + 5))
    evalset = _set([straddling], [SessionSpec("sess0001", "sessions/sess0001.md", "normal")])
    issues = validate(evalset, source_root=tmp_path)
    assert any(issue.code == "sources.range" for issue in issues), [str(i) for i in issues]


def test_an_unknown_block_is_caught(tmp_path: Path) -> None:
    path, blocks = _write_session(tmp_path)
    label = _label(blocks, sources=("sess9999-t1-b0#0#2",))
    evalset = _set([label], [SessionSpec("sess0001", "sessions/sess0001.md", "normal")])
    issues = validate(evalset, source_root=tmp_path)
    assert any(issue.code == "sources.block" for issue in issues)


def test_a_malformed_citation_is_caught(tmp_path: Path) -> None:
    path, blocks = _write_session(tmp_path)
    label = _label(blocks, sources=("sess0001-t1-b0",))
    evalset = _set([label], [SessionSpec("sess0001", "sessions/sess0001.md", "normal")])
    issues = validate(evalset, source_root=tmp_path)
    assert any(issue.code == "sources.shape" for issue in issues)


def test_a_missing_stratum_is_an_error(tmp_path: Path) -> None:
    """A layer with no sessions means the metric it exists to cover was never measured."""
    _, blocks = _write_session(tmp_path)
    sessions = [SessionSpec(f"sess{i:04d}", f"sessions/sess{i:04d}.md", "normal") for i in range(20)]
    issues = validate(_set([_label(blocks)], sessions), source_root=tmp_path)
    missing = [issue for issue in issues if issue.code == "strata.missing"]
    assert {issue.detail.split()[4] for issue in missing} == set(STRATA) - {"normal"}


def test_a_lopsided_stratum_is_only_a_warning(tmp_path: Path) -> None:
    """A share outside tolerance is a sampling accident, not a broken set."""
    _, blocks = _write_session(tmp_path)
    sessions = [
        SessionSpec(f"sess{i:04d}", f"sessions/sess{i:04d}.md", "normal") for i in range(20)
    ]
    issues = validate(_set([_label(blocks)], sessions), source_root=tmp_path)
    shares = [issue for issue in issues if issue.code == "strata.share"]
    assert shares and all(issue.severity is Severity.WARNING for issue in shares)
    assert any(issue.code == "strata.missing" for issue in issues), "missing layers are still errors"


def test_adversarial_layer_must_name_its_kind(tmp_path: Path) -> None:
    _, blocks = _write_session(tmp_path)
    sessions = _spread()
    sessions[0] = SessionSpec(sessions[0].session_id, sessions[0].file_path, "adversarial")
    issues = validate(_set([_label(blocks)], sessions), source_root=tmp_path)
    assert any(issue.code == "sessions.adversarial" for issue in issues)


def test_unknown_enum_values_are_caught(tmp_path: Path) -> None:
    _, blocks = _write_session(tmp_path)
    sessions = _spread()
    bad = _label(blocks, fact_type="guess", attributed_to="nobody", ambiguity="maybe")
    codes = {issue.code for issue in validate(_set([bad], sessions), source_root=tmp_path)}
    assert {"labels.fact_type", "labels.attributed_to", "labels.ambiguity"} <= codes


def test_debatable_is_excluded_from_the_countable_set(tmp_path: Path) -> None:
    """§3: debatable does not enter the precision denominator."""
    _, blocks = _write_session(tmp_path)
    evalset = _set(
        [_label(blocks), _label(blocks, ambiguity="debatable")],
        [SessionSpec("sess0001", "sessions/sess0001.md", "normal")],
    )
    assert len(evalset.labels) == 2
    assert len(evalset.counted) == 1


def test_dropped_labels_are_flagged_before_freezing(tmp_path: Path) -> None:
    _, blocks = _write_session(tmp_path)
    evalset = _set([_label(blocks, ambiguity="drop")], _spread())
    issues = validate(evalset, source_root=tmp_path)
    assert any(issue.code == "labels.dropped" for issue in issues)


def test_a_pair_naming_an_unknown_statement_is_caught(tmp_path: Path) -> None:
    _, blocks = _write_session(tmp_path)
    evalset = EvalSet(
        name="eval-test",
        sessions=_spread(),
        labels=[_label(blocks)],
        contradiction_pairs=[(SOURCE, "从来没有这条事实")],
    )
    issues = validate(evalset, source_root=tmp_path)
    assert any(issue.code == "pairs.unknown" for issue in issues)


def test_having_no_contradiction_pairs_is_only_a_warning(tmp_path: Path) -> None:
    _, blocks = _write_session(tmp_path)
    issues = validate(_set([_label(blocks)], _spread()), source_root=tmp_path)
    warnings = [issue for issue in issues if issue.code == "pairs.none"]
    assert warnings and warnings[0].severity is Severity.WARNING


def test_no_sessions_is_an_error_not_a_crash() -> None:
    issues = validate(EvalSet(name="x"), source_root=Path("."))
    assert any(issue.code == "strata.empty" for issue in issues)


# ------------------------------------------------------------------ round trip


def test_a_template_round_trips_through_load(tmp_path: Path) -> None:
    """The template must be loadable, or the annotator's first minute is spent debugging."""
    path, blocks = _write_session(tmp_path)
    payload = template([path], base=tmp_path)
    target = tmp_path / "eval.json"
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    evalset = load(target)
    assert evalset.name == "eval-v0"
    assert [session.session_id for session in evalset.sessions] == ["sess0001"]
    assert evalset.frozen is False
    assert evalset.labels == []


def test_template_paths_are_relative(tmp_path: Path) -> None:
    """A committed eval set must not name one machine's directory."""
    path, _ = _write_session(tmp_path)
    payload = template([path], base=tmp_path)
    assert not Path(payload["sessions"][0]["file"]).is_absolute()
    assert payload["sessions"][0]["file"] == "sessions/sess0001.md"


def test_strata_report_counts_facts_per_layer(tmp_path: Path) -> None:
    _, blocks = _write_session(tmp_path)
    sessions = [
        SessionSpec("sess0001", "sessions/sess0001.md", "normal"),
        SessionSpec("sess0002", "sessions/sess0002.md", "adversarial", ("negation",)),
    ]
    evalset = _set([_label(blocks)], sessions)
    report = strata_report(evalset)
    assert report["sessions"] == 2
    assert report["by_layer"]["normal"]["sessions"] == 1
    assert report["by_layer"]["adversarial"]["adversarial" if False else "sessions"] == 1


def test_summarise_counts_severities() -> None:
    from ams.evalset import Issue

    issues = [
        Issue(Severity.ERROR, "a", "x"),
        Issue(Severity.WARNING, "b", "y"),
        Issue(Severity.WARNING, "c", "z"),
    ]
    assert summarise(issues) == {"error": 1, "warning": 2}


def test_bounds_are_the_ones_the_spec_states() -> None:
    assert (MIN_SESSIONS, MAX_SESSIONS) == (20, 30)
    assert (MIN_FACTS, MAX_FACTS) == (300, 600)
    assert sum(STRATA.values()) == pytest.approx(1.0)
