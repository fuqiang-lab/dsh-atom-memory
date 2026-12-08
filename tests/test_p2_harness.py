"""P2 harness: zero leaks, and fencing as a pure filter.

§12's P2 gate is "泄露 = 0、命中率不降". The first half is measured directly. The second is
not measurable without relevance labels, so it is replaced by the property whose absence
*would* cost hit rate — that fencing removes exactly the foreign facts and nothing else —
and these tests pin that the replacement is really being made, not asserted.

The fixture matters as much as the assertions: three projects share their vocabulary on
purpose, and all five recall paths are live including the view channel. A leak test over
disjoint projects, or one where the vector path never fires, passes without the fence
doing any work.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "bench" / "p2" / "run.py"


def _harness():
    spec = importlib.util.spec_from_file_location("p2_harness", HARNESS)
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


def test_no_cross_project_leak(summary: dict) -> None:
    assert summary["leaks"] == []
    assert summary["gates"]["zero_cross_project_leaks"]["value"] == 0


def test_all_five_paths_fire_while_fenced(summary: dict) -> None:
    """A leak test is void if the paths it is supposed to police never run."""
    paths = set(summary["gates"]["all_recall_paths_fired_while_fenced"]["value"])
    assert {"fts", "vector", "entity", "slot", "view"} <= paths


def test_fence_is_a_pure_filter(summary: dict) -> None:
    """Fenced == unfenced restricted to the project, uncut. This is the stand-in for 命中率不降."""
    assert summary["pure_filter_failures"] == []


def test_fence_loses_nothing_at_the_cut(summary: dict) -> None:
    """A foreign fact must never take a slot that belonged to an own fact."""
    assert summary["under_filled"] == []


def test_cross_project_edge_is_not_walked(summary: dict) -> None:
    """The generator refuses cross-project edges, so the fence's expansion filter has to be
    tested with a hand-built one; otherwise nothing exercises it."""
    cross = summary["cross_project_edge"]
    assert cross["leaked"] == 0
    assert cross["edge"]


def test_the_fixture_is_adversarial(summary: dict) -> None:
    """Identical vocabulary across projects, or the leak test proves nothing."""
    assert summary["facts"] >= 20
    assert len(summary["projects"]) == 3
    assert summary["probe_cases"] >= 6


def test_an_unfenced_search_would_see_foreign_facts() -> None:
    """Sanity on the fixture: if the fence were removed, there is something to leak.

    Without this, every leak assertion in this file would also pass on a store where the
    projects share no vocabulary — that is, on a store where the fence was never exercised.
    """
    from ams.edges import EdgeGenerator
    from ams.index import Indexer
    from ams.retrieve import Retriever
    from ams.storage.db import Database
    from ams.store import FactStore

    harness = _harness()
    database = Database.in_memory()
    database.migrate()
    try:
        store = FactStore(database)
        harness.seed(store)
        EdgeGenerator(store).generate()
        indexer = Indexer(store, embedder=harness._Embedder())
        indexer.repair()
        result = Retriever(store, indexer).search(harness.SHARED[0], None, limit=200)
        projects = {
            fact.project_id
            for hit in result.hits
            if (fact := store.get(hit.fact_id)) is not None
        }
        assert len(projects) > 1, "the fixture's projects do not overlap; the fence is untested"
    finally:
        database.close()
