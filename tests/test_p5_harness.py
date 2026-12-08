"""P5 harness: the answer boundary.

P1–P4 measured the derived layers. This measures the handful of operations a caller and an
operator run every day, where an invariant that held in a unit test can quietly stop holding.

The gate that matters most is the first: invariant 5's second half was implemented and had
never been measured against anything outside the code that implements it. Thirty labelled
contradictions reaching the store and thirty being co-presented is the first number in this
project that says the presentation actually works.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "bench" / "p5" / "run.py"


def _harness():
    spec = importlib.util.spec_from_file_location("p5_harness", HARNESS)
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
    assert summary["all_gates_pass"]


def test_contradictions_are_co_presented_against_independent_labels(summary: dict) -> None:
    """Measured against the corpus's labels, not against the system's own opinion."""
    contradictions = summary["contradictions"]
    assert contradictions["labelled_pairs"] == 30
    assert contradictions["recorded_pairs"] > 0
    assert contradictions["copresented_rate"] == 1.0
    assert contradictions["missing_samples"] == []


def test_the_detection_rate_is_reported_not_gated(summary: dict) -> None:
    """It measures extraction and slot normalisation, which are P0a's numbers."""
    contradictions = summary["contradictions"]
    assert 0.0 <= contradictions["labelled_pairs_reach_the_store"] <= 1.0
    assert "labelled_pairs_reach_the_store" not in summary["gates"]


def test_packing_stays_inside_both_budgets(summary: dict) -> None:
    packing = summary["packing"]
    assert packing["tokens"] <= 400
    assert packing["items"] <= 8
    assert packing["dropped_facts"] > 0, "the fixture must actually press the budget"


def test_no_packed_item_lacks_a_citation(summary: dict) -> None:
    assert summary["packing"]["uncited"] == 0
    assert summary["packing"]["items"] > 0


def test_forget_is_observable_from_the_outside(summary: dict) -> None:
    """Six properties, and each one is a different way a delete could go wrong."""
    forgetting = summary["forgetting"]
    assert forgetting["was_retrievable"], "the fixture must pick a fact that was findable"
    assert forgetting["gone_from_search"]
    assert forgetting["still_exists"], "a tombstone is not a delete"
    assert forgetting["evidence_kept"]
    assert forgetting["text_not_quotable"]
    assert forgetting["removal_visible"], "a silent removal is indistinguishable from absence"
    assert forgetting["logged"]


def test_cli_exit_codes_are_trustworthy(summary: dict) -> None:
    assert summary["cli"]["exit_codes"] == [0, 1]


def test_the_store_is_clean_before_the_operations(summary: dict) -> None:
    """Otherwise the gates measure recovery from damage the harness did not introduce."""
    consistency = summary["consistency"]
    assert consistency["dangling"] == 0
    assert consistency["unreferenced"] == 0
