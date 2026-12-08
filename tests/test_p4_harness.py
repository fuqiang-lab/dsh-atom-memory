"""P4 measurement harness: the coverage gate and the scheduler decision.

§12's P4 criterion is a decision rule, not a feature, so the tests pin three things:
coverage is genuinely 100% (with views actually present, or it would be a tautology), the
stored views agree with the live path, and the decision is *derived* from the measurement
rather than asserted.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "bench" / "p4" / "run.py"


def _harness():
    spec = importlib.util.spec_from_file_location("p4_harness", HARNESS)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def summary() -> dict:
    return _harness().measure()


def test_every_gate_passes(summary: dict) -> None:
    failed = {name: gate["value"] for name, gate in summary["gates"].items() if not gate["pass"]}
    assert failed == {}


def test_coverage_is_not_a_tautology(summary: dict) -> None:
    """100% over a table with no lesson views would pass and mean nothing."""
    coverage = summary["coverage"]
    assert coverage["views"] > 0
    assert coverage["by_kind"]["lesson"]["views"] > 0
    assert coverage["by_kind"]["playbook"]["views"] > 0
    assert coverage["coverage"] == 1.0
    assert coverage["uncovered"] == []


def test_stored_views_match_the_live_path(summary: dict) -> None:
    """Invariant 6, measured on every view rather than on a sample."""
    assert summary["queries"]
    assert all(query["answers_agree"] for query in summary["queries"])


def test_decision_follows_the_thirty_percent_rule(summary: dict) -> None:
    """The phase's exit criterion is conditional, so the decision must be computed."""
    decision = summary["decision"]
    benefit = summary["summary"]["mean_end_to_end_benefit"]["conservative"]
    expected = "build" if benefit >= 0.30 else "skip"
    assert decision["benefit_used"] == benefit
    assert decision["scheduler"] == expected


def test_break_even_matches_the_formula() -> None:
    """At the break-even size the modelled benefit must equal the gate, or the number lies."""
    harness = _harness()
    ms_per_fact = 0.01
    facts = harness._break_even(ms_per_fact, 2000.0)
    assert facts is not None
    benefit = harness._benefit(facts * ms_per_fact, 0.0, 2000.0)
    assert benefit == pytest.approx(harness.BENEFIT_GATE, abs=1e-3)


def test_break_even_is_none_without_a_measurement() -> None:
    assert _harness()._break_even(None, 2000.0) is None


def test_reflection_is_cheaper_than_the_induction(summary: dict) -> None:
    """If a lookup were not cheaper, nothing about reflection would be worth deciding."""
    counted = summary["summary"]
    assert counted["mean_lookup_ms"] < counted["mean_live_ms"]
    assert counted["mean_induction_benefit"] > 0.9
