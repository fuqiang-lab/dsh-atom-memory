"""P2: does the project fence hold, and does it cost anything?

§12's exit criterion is "泄露 = 0、命中率不降". The first half is decidable and is measured
directly. The second half is not, on a corpus with no relevance labels — so it is replaced
by the property that *would* make hit rate drop, and that is decidable:

    fencing must be a pure filter.

If the fenced result is exactly the unfenced result restricted to the queried project, then
fencing cannot have cost a single answer. Under-filling is the way a fence damages quality
(post-filtering a KNN top-k is the classic case: it returns fewer rows than asked for), and
under-filling shows up as a set that is smaller than the filtered unfenced set.

Run: ``PYTHONPATH=src python bench/p2/run.py``

**The store is built to make leaking easy.** Three projects share the vocabulary on purpose —
every project talks about 结算, 对账 and 回调, and each has facts whose text is identical
across projects. A corpus where the projects use disjoint words would pass a leak test
without the fence doing anything.
"""

from __future__ import annotations

import json
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ams.edges import EdgeGenerator
from ams.index import Indexer
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.reflect import consolidate_and_save
from ams.retrieve import Retriever
from ams.storage.db import open_database
from ams.store import FactStore, build_fact, record_edge

REPORT = ROOT / "bench" / "p2" / "reports" / "p2-fence.json"

PROJECTS = ("alpha", "beta", "gamma")
# Shared by all three projects: the fence has to separate them by project id alone, not by
# vocabulary. This is what makes the leak test non-vacuous.
SHARED = ("结算", "对账", "回调")
LARGE = 200  # comfortably above this fixture's fact count and below vec0's k cap


class _Embedder:
    """Feature-hashed bag of words, stable across processes."""

    dim = 512

    def __call__(self, texts):
        from ams.text import tokenize

        out = []
        for text in texts:
            vector = [0.0] * self.dim
            for token in tokenize(text):
                vector[zlib.crc32(token.encode("utf-8")) % self.dim] += 1.0
            norm = sum(value * value for value in vector) ** 0.5 or 1.0
            out.append([value / norm for value in vector])
        return out


def _add(
    store: FactStore,
    statement: str,
    *,
    project_id: str,
    subject: str,
    day: str = "2026-12-08",
    fact_type: FactType = FactType.RISK,
) -> str:
    block = f"{project_id}-{abs(hash(statement)) % 10**8}"
    fact = build_fact(
        statement=statement,
        sources=(
            FactSource(
                file_path=f"sessions/{project_id}.md",
                block_id=block,
                block_hash="h",
                char_start=0,
                char_end=max(1, len(statement)),
            ),
        ),
        project_id=project_id,
        fact_type=fact_type,
        attributed_to=AttributedTo.USER,
        subject=subject,
        predicate="状态",
        object_="x",
        valid_from=day,
        entity_anchors=(subject, SHARED[0]),
    )
    return store.add(fact).fact.fact_id


def seed(store: FactStore) -> dict[str, list[str]]:
    """Three projects, deliberately overlapping. Returns project -> fact ids.

    Three groups per project, for three different reasons:

    * one fact per shared word, so every project has a lexical and vector twin in the
      other two;
    * three facts on the *same* slot across three days, which is the smallest thing the
      induction calls a pattern — without these there are no views, the fifth recall path
      never fires, and the leak test would be silent about it;
    * facts unique to the project, so a fenced query has something of its own to find.
    """
    seeded: dict[str, list[str]] = {project: [] for project in PROJECTS}
    for project in PROJECTS:
        for index, shared in enumerate(SHARED):
            # The statement text is identical across projects except for the project name,
            # so a lexical or vector match is guaranteed to have a foreign twin.
            seeded[project].append(
                _add(
                    store,
                    f"{shared}任务在{project}的回归风险",
                    project_id=project,
                    subject=shared,
                    day=f"2026-12-{8 + index:02d}",
                )
            )
        for index in range(3):
            seeded[project].append(
                _add(
                    store,
                    f"{SHARED[0]}回归在{project}的第{index}次复盘",
                    project_id=project,
                    subject=f"{SHARED[0]}回归",
                    day=f"2026-12-{11 + index:02d}",
                )
            )
        for index in range(3):
            seeded[project].append(
                _add(
                    store,
                    f"{project}独有的支付网关变更{index}",
                    project_id=project,
                    subject=f"{project}网关",
                    day=f"2026-12-{15 + index:02d}",
                )
            )
    return seeded


def probes(store: FactStore, seeded: dict[str, list[str]]) -> list[tuple[str, str]]:
    """Three probes per project: shared vocabulary, project-specific, and the view's slot."""
    out: list[tuple[str, str]] = []
    for project in PROJECTS:
        out.append((SHARED[0], project))
        out.append((f"{project}网关", project))
        # Names the whole slot of that project's view, which is what the strict matching
        # rule in ``_recall_views`` requires before the view channel fires.
        out.append((f"{SHARED[0]}回归", project))
    return out


def measure() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        database = open_database(Path(tmp) / "p2.sqlite3")
        try:
            store = FactStore(database)
            seeded = seed(store)
            EdgeGenerator(store).generate()
            # A store with views too, so the fifth recall path is live during the test.
            consolidate_and_save(store)
            # The worst case for expansion: a hand-built edge joining two projects. The
            # generator refuses to create one, which is exactly why the fence cannot be
            # tested by relying on the generator alone.
            record_edge(
                store,
                src_fact=seeded["alpha"][0],
                dst_fact=seeded["beta"][0],
                etype="same_entity",
                evidence_ref=f"alpha-{abs(hash('x')) % 100}",
            )
            indexer = Indexer(store, embedder=_Embedder())
            indexer.repair()
            retriever = Retriever(store, indexer)
            return _measure(store, retriever, seeded)
        finally:
            database.close()


def _measure(store: FactStore, retriever: Retriever, seeded: dict[str, list[str]]) -> dict:
    cases = probes(store, seeded)
    leaks: list[dict[str, object]] = []
    paths_seen: set[str] = set()
    pure_filter_failures: list[dict[str, object]] = []
    under_filled: list[dict[str, object]] = []

    for query, project in cases:
        for depth in (0, 1):
            fenced = retriever.search(query, project, limit=LARGE, depth=depth)
            paths_seen |= set(fenced.path_sizes)
            for hit in fenced.hits:
                fact = store.get(hit.fact_id)
                if fact is None or fact.project_id != project:
                    leaks.append(
                        {
                            "query": query,
                            "project": project,
                            "depth": depth,
                            "fact_project": None if fact is None else fact.project_id,
                            "path": list(hit.paths),
                        }
                    )

        # Pure filter: fenced == unfenced restricted to this project, at a limit large
        # enough that both are uncut.
        unfenced = retriever.search(query, None, limit=LARGE)
        expected = {
            hit.fact_id
            for hit in unfenced.hits
            if (fact := store.get(hit.fact_id)) is not None and fact.project_id == project
        }
        actual = {hit.fact_id for hit in retriever.search(query, project, limit=LARGE).hits}
        if actual != expected:
            pure_filter_failures.append(
                {
                    "query": query,
                    "project": project,
                    "missing": sorted(expected - actual),
                    "extra": sorted(actual - expected),
                }
            )

        # Nothing of yours may fall out of the cut because a foreign fact took the slot.
        cut_unfenced = retriever.search(query, None, limit=5)
        own_in_cut = {
            hit.fact_id
            for hit in cut_unfenced.hits
            if (fact := store.get(hit.fact_id)) is not None and fact.project_id == project
        }
        cut_fenced = {hit.fact_id for hit in retriever.search(query, project, limit=5).hits}
        if not own_in_cut <= cut_fenced:
            under_filled.append(
                {"query": query, "project": project, "lost": sorted(own_in_cut - cut_fenced)}
            )

    cross_project = _cross_project_edge_walked(store, retriever, seeded)

    gates = {
        "zero_cross_project_leaks": {
            "value": len(leaks),
            "target": "== 0",
            "pass": len(leaks) == 0,
        },
        "all_recall_paths_fired_while_fenced": {
            "value": sorted(paths_seen),
            "target": "fts, vector, entity, slot, view all present",
            "pass": {"fts", "vector", "entity", "slot", "view"} <= paths_seen,
        },
        "fence_is_a_pure_filter": {
            "value": len(pure_filter_failures),
            "target": "== 0",
            "pass": len(pure_filter_failures) == 0,
        },
        "fence_loses_nothing_at_the_cut": {
            "value": len(under_filled),
            "target": "== 0",
            "pass": len(under_filled) == 0,
        },
        "cross_project_edge_not_walked": {
            "value": cross_project,
            "target": "no foreign fact reached",
            "pass": cross_project["leaked"] == 0,
        },
    }
    return {
        "corpus": "p2-fixture",
        "projects": list(PROJECTS),
        "facts": store.count(),
        "probe_cases": len(cases),
        "leaks": leaks[:10],
        "pure_filter_failures": pure_filter_failures[:10],
        "under_filled": under_filled[:10],
        "cross_project_edge": cross_project,
        "gates": gates,
        "all_gates_pass": all(gate["pass"] for gate in gates.values()),
        "note": (
            "命中率不降 is replaced by fence exactness: with no relevance labels a hit rate "
            "cannot say whether the fence cost an answer, but a fenced result that is not "
            "exactly the unfenced result restricted to the project proves it did."
        ),
    }


def _cross_project_edge_walked(
    store: FactStore, retriever: Retriever, seeded: dict[str, list[str]]
) -> dict[str, object]:
    """A hand-built cross-project edge must not carry expansion into the other project."""
    result = retriever.search(SHARED[0], "alpha", limit=LARGE, depth=1, expand=50)
    foreign = [
        hit.fact_id
        for hit in result.hits
        if (fact := store.get(hit.fact_id)) is not None and fact.project_id != "alpha"
    ]
    return {
        "edge": [seeded["alpha"][0], seeded["beta"][0]],
        "leaked": len(foreign),
        "foreign": foreign[:5],
    }


def main() -> int:
    summary = measure()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"projects            : {summary['projects']}")
    print(f"facts               : {summary['facts']}")
    print(f"probe cases         : {summary['probe_cases']}  (x2 depths)")
    print(f"cross-project edge  : {summary['cross_project_edge']}")
    print()
    for name, gate in summary["gates"].items():
        mark = "PASS" if gate["pass"] else "FAIL"
        print(f"  {mark}  {name:36} {gate['value']}  (target {gate['target']})")
    print()
    print("all gates pass" if summary["all_gates_pass"] else "GATES FAILED")
    return 0 if summary["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
