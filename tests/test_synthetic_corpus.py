"""End-to-end assertions over the synthetic corpus.

These are structural checks with a known answer, because the generator recorded exactly
where each sentence landed. They guard the invariants the corpus exists to exercise:

* anchoring is exact (an off-by-one is a hard failure, not a judgement call);
* the dedup key separates the dimensions it claims to separate (same day vs different
  day, same object vs different object);
* the adversarial filters fire on the kinds they name.

They deliberately do **not** assert on precision or recall. Those numbers come from the
oracle stand-in, which replays the generator's own answer, so asserting them would only
be restating the generator.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

from bench.synth.generate import (  # noqa: E402
    CORPUS_VERSION,
    Kind,
    build_corpus,
    build_seed_facts,
    session_day,
)
from bench.synth.run import (  # noqa: E402
    oracle_extract,
    run_oracle_pipeline,
    run_source_change_scenarios,
)
from ams.blocks import segment_session, verify_offsets  # noqa: E402
from ams.store import FactStore  # noqa: E402
from ams.storage.db import open_database  # noqa: E402


@pytest.fixture(scope="module")
def corpus():
    return build_corpus(total=600, sessions=30)


@pytest.fixture(scope="module")
def pipeline(corpus):
    return run_oracle_pipeline(corpus)


# --------------------------------------------------------------------- corpus


def test_corpus_shape(corpus) -> None:
    assert len(corpus) == 30
    assert sum(len(s.facts) for s in corpus) == 690
    assert sum(len(s.anchors) for s in corpus) == 660


def test_sessions_advance_by_one_day(corpus) -> None:
    """Design C: distinct days are distinct assertion slots."""
    assert session_day(0) == "2026-12-01"
    assert session_day(29) == "2026-12-30"
    base_days = {
        f.valid_from
        for s in corpus
        for f in s.facts
        if f.valid_from and not f.note
    }
    assert len(base_days) == 30
    # The different-day probes deliberately land on a 31st day, one past the run.
    all_days = {f.valid_from for s in corpus for f in s.facts if f.valid_from}
    assert all_days - base_days == {"2026-12-31T00:00:00Z"}


def test_block_offsets_resolve_exactly(corpus) -> None:
    """Anchoring is the one thing a synthetic corpus measures better than a human one."""
    for session in corpus:
        blocks = segment_session(session.text, session.session_id, file_path=session.source_path)
        verify_offsets(session.text, blocks)


def test_every_anchor_points_at_its_own_sentence(corpus) -> None:
    for session in corpus:
        for fact in session.facts:
            if fact.fact_id not in session.anchors:
                continue
            _, start, end = session.anchors[fact.fact_id]
            assert session.text[start:end] == fact.render()


def test_base_sentences_are_unique_within_a_session(corpus) -> None:
    """Two independent base facts must never collide by accident."""
    for session in corpus:
        rendered = [
            f.render() for f in session.facts if f.kind is not Kind.ACK and not f.note
        ]
        assert len(rendered) == len(set(rendered)), session.session_id


# ------------------------------------------------------------------- pipeline


def test_oracle_anchoring_is_exact(pipeline) -> None:
    assert pipeline.anchor_exact == 660
    assert pipeline.anchor_missed == 0


def test_merge_probe_merges(pipeline) -> None:
    assert pipeline.probe_outcomes["merge_probe:merged"] == 30


def test_different_day_probe_stays_separate(pipeline) -> None:
    """The key reads valid_from, so a different day must not fold into the base fact."""
    assert pipeline.probe_outcomes.get("different_day_probe:inserted") == 30


def test_contradiction_probe_contradicts(pipeline) -> None:
    """Same slot, different object must produce a contradiction, never a merge."""
    assert pipeline.probe_outcomes.get("contradiction_probe:collided_contradiction") == 30
    assert pipeline.probe_outcomes.get("contradiction_probe:merged") is None


def test_contradictions_are_never_auto_resolved(pipeline) -> None:
    db = open_database(":memory:")
    db.migrate()
    store = FactStore(db)
    for session in build_corpus(total=60, sessions=3):
        oracle_extract(session, store)
    rows = db.connection.execute(
        "SELECT resolution FROM edges WHERE etype = 'contradicts'"
    ).fetchall()
    assert rows
    assert all(row["resolution"] is None for row in rows)
    db.close()


def test_adversarial_kinds_all_stored_as_recorded(pipeline) -> None:
    """Negations and agent inferences must survive; hypotheticals must stay discussion."""
    assert pipeline.probe_outcomes["negation:inserted"] == 36
    assert pipeline.probe_outcomes["hypothetical:inserted"] == 36
    assert pipeline.probe_outcomes["agent_inference:inserted"] == 30


def test_merge_probe_shares_the_base_fact(pipeline) -> None:
    """A merge must fold evidence, not create a second row."""
    assert pipeline.stored == 660
    assert pipeline.merged == 30


# --------------------------------------------------------------- source change


def test_source_change_scenarios_hold(corpus) -> None:
    result = run_source_change_scenarios(corpus)
    assert result["baseline"]["provenance_coverage"] == 1.0
    assert result["baseline"]["evidence_mismatch_rate"] == 0.0

    edit = result["in_place_edit"]
    assert edit["action"] == "in_place_edit"
    assert edit["invalidated"] > 0
    assert edit["metrics"]["provenance_coverage"] == 1.0
    assert edit["metrics"]["evidence_mismatch_rate"] > 0.0
    assert edit["evidence_state"] == "source_changed"

    delete = result["delete"]
    assert delete["action"] == "deleted"
    assert delete["tombstoned"] > 0
    assert delete["evidence_state"] == "deleted"
    assert delete["statement_withheld"] is True


# ---------------------------------------------------------------- corpus guard


def test_generator_is_deterministic() -> None:
    first = build_seed_facts(total=60, sessions=3, seed=7)
    second = build_seed_facts(total=60, sessions=3, seed=7)
    assert [[f.fact_id for f in g] for g in first] == [[f.fact_id for f in g] for g in second]


def test_corpus_marks_itself_unscored() -> None:
    """A synthetic corpus must never be mistaken for the P0a gate."""
    assert CORPUS_VERSION.startswith("synthetic-")