"""Validate a candidate eval set against `docs/评估集规范.md`.

P0a's first deliverable is the ruler, and this is the check that the ruler is straight. Run
it before freezing `eval-v0`; run it again in CI so a set edited by hand later cannot quietly
lose a stratum.

```
$env:PYTHONPATH="src"; python bench/eval/validate.py <path-to-eval.json> [--root DIR]
$env:PYTHONPATH="src"; python bench/eval/validate.py --template bench/synth/data/sessions
```

Exit code: 0 when the set has no errors, 1 otherwise. Warnings never fail the run — a share
outside tolerance is a sampling accident, and treating it as failure is how a tolerance turns
into a rubber stamp.

``--template`` prints a blank annotation file for the given session directory instead of
validating. It is deliberately empty: §1 forbids the labels coming from the extractor, and a
template that suggested facts would be exactly that anchoring.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ams.evalset import Severity, load, strata_report, summarise, template, validate


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = ROOT
    if "--root" in argv:
        index = argv.index("--root")
        root = Path(argv[index + 1]).resolve()
        del argv[index : index + 2]

    if "--template" in argv:
        index = argv.index("--template")
        target = Path(argv[index + 1]).resolve()
        files = sorted(target.rglob("*.md"))
        if not files:
            print(f"no session files under {target}", file=sys.stderr)
            return 1
        print(json.dumps(template(files, base=root), ensure_ascii=False, indent=2))
        return 0

    if not argv:
        print(__doc__)
        return 1

    path = Path(argv[0])
    evalset = load(path)
    issues = validate(evalset, source_root=root)

    report = strata_report(evalset)
    print(f"eval set            : {evalset.name}  frozen={evalset.frozen}")
    print(f"sessions            : {report['sessions']}")
    print(
        f"facts               : {report['facts']} total,"
        f" {report['counted_facts']} counted (debatable excluded)"
    )
    print()
    for layer, row in report["by_layer"].items():
        print(
            f"  {layer:14} {row['sessions']:3} sessions  {row['share']:6.1%}"
            f"  (target {row['target']:.0%})   {row['facts']} facts"
        )
    print()

    if not issues:
        print("no issues: the set matches the spec")
        return 0

    for issue in issues:
        print(f"  {issue}")
    counts = summarise(issues)
    print()
    print(f"{counts['error']} error(s), {counts['warning']} warning(s)")
    return 0 if counts["error"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
