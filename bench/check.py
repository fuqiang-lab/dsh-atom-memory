"""One entry point for every gate that is actually measured.

There are six bench scripts and only five of them decide anything:

``bench/p1/audit.py``   edge quality — precision against the contradiction labels, no
                        direction errors, bounded fan-out, no dangling citations.
``bench/p2/run.py``     the project fence — zero leaks, and fencing as a pure filter.
``bench/p3/run.py``     source-change safety — five gates on an edited and repaired store.
``bench/p4/run.py``     reflection — evidence coverage, and the scheduler decision.
``bench/p5/run.py``     the answer boundary — contradiction co-presentation, packing budgets,
                        governance, and the CLI's exit codes.

``bench/p1/run.py`` is deliberately excluded. Its lift and noise figures are produced by
a probe set built from the graph, so they test whether the graph helps by asking the
graph; ``bench/p1/README.md`` explains why the gate was replaced. Including it here would
put an unmeasurable number in a table that people read as pass/fail.

Run: ``PYTHONPATH=src python bench/check.py``

``--json`` writes ``bench/reports/check.json``. The exit code is 0 only when every gate
in every set passes, so this can be wired into a pre-commit hook or CI without a second
translation step.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

REPORT = ROOT / "bench" / "reports" / "check.json"

SETS = (
    ("p1-edges", ROOT / "bench" / "p1" / "audit.py", "§12 P1: are the generated edges correct?"),
    ("p2-fence", ROOT / "bench" / "p2" / "run.py", "§12 P2: does the project fence hold?"),
    ("p3-source-change", ROOT / "bench" / "p3" / "run.py", "§12 P3: still trustworthy after an edit?"),
    ("p4-reflection", ROOT / "bench" / "p4" / "run.py", "§12 P4: what does reflection buy?"),
    ("p5-operational", ROOT / "bench" / "p5" / "run.py", "the answer boundary: co-presentation, budgets, governance, CLI"),
)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader, f"cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_set(name: str, path: Path, purpose: str) -> dict:
    """Measure one gate set in-process and normalise the result.

    In-process rather than by subprocess: every harness already exposes a ``measure()``
    that returns a dict, so going through a shell would only add parsing. It also means a
    failure raises here with a traceback instead of becoming an exit code nobody reads.
    """
    started = time.perf_counter()
    module = _load(name.replace("-", "_"), path)
    summary = module.measure()
    gates = summary.get("gates", {})
    return {
        "set": name,
        "purpose": purpose,
        "source": str(path.relative_to(ROOT)),
        "gates": {
            gate: {"value": payload.get("value"), "pass": bool(payload.get("pass"))}
            for gate, payload in gates.items()
        },
        "passed": bool(gates) and all(payload.get("pass") for payload in gates.values()),
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
        "decision": summary.get("decision"),
    }


def check(only: tuple[str, ...] | None = None) -> dict:
    selected = [entry for entry in SETS if only is None or entry[0] in only]
    sets = [run_set(*entry) for entry in selected]
    return {
        "sets": sets,
        "passed": bool(sets) and all(entry["passed"] for entry in sets),
        "gates_total": sum(len(entry["gates"]) for entry in sets),
        "gates_failed": [
            f"{entry['set']}.{gate}"
            for entry in sets
            for gate, payload in entry["gates"].items()
            if not payload["pass"]
        ],
    }


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    result = check()
    if "--json" in argv:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    for entry in result["sets"]:
        mark = "PASS" if entry["passed"] else "FAIL"
        print(f"{mark}  {entry['set']:18} {entry['purpose']}")
        for gate, payload in entry["gates"].items():
            print(
                f"        {'ok ' if payload['pass'] else 'BAD'} {gate:38} {payload['value']}"
            )
        if entry.get("decision"):
            print(f"        --- scheduler decision: {entry['decision']['scheduler']}")
        print(f"        ({entry['elapsed_ms']} ms)")

    print()
    print(f"gates: {result['gates_total'] - len(result['gates_failed'])}/{result['gates_total']} pass")
    if result["gates_failed"]:
        print("failed: " + ", ".join(result["gates_failed"]))
    print()
    print("all measured gates pass" if result["passed"] else "GATES FAILED")
    print("bench/p1/run.py is not included: its lift and noise figures are unmeasurable.")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
