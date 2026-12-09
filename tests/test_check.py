"""`bench/check.py` — the single gate entry point.

The point of this file is that there is exactly one place that answers "is the system
passing", so a reader does not have to know which of four bench scripts decide anything.
These tests pin that claim: the aggregate covers every measured gate, excludes the one
script whose numbers are not measurable, and its verdict is the conjunction of the parts.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "bench" / "check.py"


def _module():
    spec = importlib.util.spec_from_file_location("bench_check", CHECK)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def result() -> dict:
    return _module().check()


def test_every_gate_passes(result: dict) -> None:
    assert result["gates_failed"] == []
    assert result["passed"]


def test_all_five_gate_sets_run(result: dict) -> None:
    assert {entry["set"] for entry in result["sets"]} == {
        "p1-edges",
        "p2-fence",
        "p3-source-change",
        "p4-reflection",
        "p5-operational",
    }
    # A count, not a name list: the point is that adding a gate set cannot silently drop a
    # gate. The numbers below only move when a gate is added or removed on purpose, and the
    # bench README carries the same figure.
    assert result["gates_total"] == 27


def test_the_unmeasurable_script_is_excluded() -> None:
    """Including bench/p1/run.py would put an unmeasurable number in a pass/fail table.

    Asserted on the full path, not the filename: p3 and p4 are both called ``run.py``, so a
    name check would pass for the wrong reason and fail for the wrong reason.
    """
    relative = {str(entry[1].relative_to(ROOT)).replace("\\", "/") for entry in _module().SETS}
    assert "bench/p1/run.py" not in relative
    assert relative == {
        "bench/p1/audit.py",
        "bench/p2/run.py",
        "bench/p3/run.py",
        "bench/p4/run.py",
        "bench/p5/run.py",
    }


def test_a_gate_set_is_a_conjunction(result: dict) -> None:
    for entry in result["sets"]:
        expected = all(gate["pass"] for gate in entry["gates"].values())
        assert entry["passed"] is expected


def test_verdict_is_the_conjunction_of_the_sets(result: dict) -> None:
    assert result["passed"] is all(entry["passed"] for entry in result["sets"])


def test_only_filter_narrows_the_run() -> None:
    """A single set must be runnable on its own, or a broken harness blocks every check."""
    narrow = _module().check(only=("p1-edges",))
    assert [entry["set"] for entry in narrow["sets"]] == ["p1-edges"]
    assert narrow["gates_total"] == 4


def test_every_gate_reports_a_value(result: dict) -> None:
    for entry in result["sets"]:
        for gate, payload in entry["gates"].items():
            assert payload["value"] is not None, f"{entry['set']}.{gate} has no value"


def test_the_scheduler_decision_is_carried_through(result: dict) -> None:
    """P4's exit criterion is a decision; the aggregate must surface it, not drop it."""
    p4 = next(entry for entry in result["sets"] if entry["set"] == "p4-reflection")
    assert p4["decision"] is not None
    assert p4["decision"]["scheduler"] in {"build", "skip"}
