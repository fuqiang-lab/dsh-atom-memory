"""P3 end-to-end gate check on the synthetic corpus.

`bench/p3/run.py` measures the five exit gates against the real session files. This test
runs the same harness so a regression cannot pass review by only breaking the bench
script, and it pins the gates as assertions rather than as a printed report nobody diffs.

The harness takes under a second, so it belongs in the normal suite.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "bench" / "p3" / "run.py"


def _harness():
    spec = importlib.util.spec_from_file_location("p3_harness", HARNESS)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def summary() -> dict:
    return _harness().measure()


def test_every_p3_gate_passes(summary: dict) -> None:
    failed = {
        name: gate["value"] for name, gate in summary["gates"].items() if not gate["pass"]
    }
    assert failed == {}
    assert summary["all_gates_pass"]


def test_baseline_is_clean_before_the_source_changes(summary: dict) -> None:
    """Otherwise the gates would be measuring recovery from damage nobody introduced."""
    baseline = summary["baseline"]
    assert baseline["breaches"] == []
    assert baseline["dangling_edge_rate"] == 0.0
    assert baseline["evidence_mismatch_rate"] == 0.0


def test_the_source_change_is_actually_detected(summary: dict) -> None:
    damaged = summary["after_source_change"]
    assert damaged["evidence_mismatch_rate"] > 0.0
    assert damaged["tombstoned"] > 0
    assert "evidence_mismatch" in damaged["breaches"]


def test_deleted_block_tombstones_rather_than_deletes(summary: dict) -> None:
    triage = summary["triage"]
    assert triage["tombstoned"]
    assert summary["gates"]["tombstone_retention_full"]["value"] == 1.0


def test_automatic_repair_never_rebuilds(summary: dict) -> None:
    """G5: escalation escalates and alarms. It does not go and rebuild on its own."""
    attempts = summary["automatic_repair"]["attempts"]
    assert 3 not in attempts
    assert summary["automatic_repair"]["resolved"] is False


def test_rollback_gate_was_not_trivially_satisfied(summary: dict) -> None:
    """A rollback proves nothing if the rebuild it undid changed nothing."""
    rollback = summary["rollback"]
    assert rollback["rebuild_changed_something"] is True
    assert rollback["restores_state"] is True


def test_restoring_the_source_returns_the_facts(summary: dict) -> None:
    assert summary["source_restored"]["breaches"] == []
    assert summary["source_restored"]["evidence_mismatch_rate"] == 0.0
