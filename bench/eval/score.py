"""Score an extractor against a frozen eval set. The P0a gate's entry point.

`ams.bench.score()` has been able to compute the gate since P0a; nothing wired it to a real
eval set, so the gate has never run. This is the wiring, and it is deliberately the whole of
it — no thresholds are relaxed, no defaults are invented.

**What it does not do: produce the eval set.** `docs/评估集规范.md` makes the annotation the
first deliverable and forbids the labels coming from the extractor, so a scorer that
synthesised labels would be measuring itself. `eval-v0` needs 1–2 person-days of human
annotation; until it exists this script exits with "not measured", which is the true state.

Run:

```
$env:PYTHONPATH="src"; python bench/eval/score.py bench/eval/eval-v0.json --project p1
```

Requires `AMS_SIDE_LLM_ENDPOINT` and `AMS_SIDE_LLM_MODEL`; the side LLM is the only model the
system is allowed to use (G2), and the shared client enforces that at construction.

Exit codes: 0 the gate passed, 1 the gate failed, 2 the eval set is missing or unusable, 3 the
gate could not be measured. ``3`` exists so "we did not measure" can never be mistaken for a
pass or a fail in a script.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ams.bench import Label, Prediction, score
from ams.blocks import segment_session
from ams.config import Config
from ams.evalset import load, validate
from ams.extract import Extractor
from ams.llm import SideLlmClient
from ams.storage.db import open_database
from ams.store import FactStore

REPORTS = ROOT / "bench" / "reports"


def main(
    argv: list[str] | None = None,
    *,
    transport: object | None = None,
    reports: Path | None = None,
) -> int:
    """Score an extractor. ``transport`` and ``reports`` exist for the executable test.

    The success path of this script calls a model, so without a seam it can only ever be
    reviewed by reading it — and a measurement tool that has never produced a report is a
    tool nobody should trust with the project's central gate. The two keyword arguments let
    a test drive the whole path with a stub transport and a temporary report directory; the
    command line surface does not expose them.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_set", type=Path)
    parser.add_argument("--project", default="eval")
    parser.add_argument("--extractor-version", default=None)
    parser.add_argument("--root", type=Path, default=ROOT, help="where session files live")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if not args.eval_set.is_file():
        print(f"error: {args.eval_set} does not exist", file=sys.stderr)
        print(
            "P0a is not measured: the eval set needs 1-2 person-days of annotation."
            " See docs/评估集规范.md and bench/eval/README.md.",
            file=sys.stderr,
        )
        return 2

    evalset = load(args.eval_set)
    issues = validate(evalset, source_root=args.root)
    errors = [issue for issue in issues if issue.severity.value == "error"]
    if errors:
        for issue in errors:
            print(f"  {issue}", file=sys.stderr)
        print(f"{len(errors)} error(s): the eval set is not usable", file=sys.stderr)
        return 2

    try:
        config = Config.from_env(db_path=Path(tempfile.mkdtemp()) / "score.sqlite3")
    except Exception as exc:  # noqa: BLE001 - any config failure means "cannot measure"
        print(f"cannot measure: {exc}", file=sys.stderr)
        return 3

    labels, pairs = load_labels(args.eval_set)
    predictions, prompt_version = _extract(
        evalset, config, args.root, project=args.project, transport=transport
    )

    report = score(
        labels=labels,
        predictions=predictions,
        eval_set=evalset.name,
        extractor_version=args.extractor_version or "0.1.0",
        prompt_version=prompt_version,
        model=config.llm.side_llm_model,
        sessions=len(evalset.sessions),
        contradiction_pairs=pairs,
        # The store's own contradictions are keyed by fact id, while the eval set keys its
        # pairs by label statement. Mapping between them would be a second matching problem
        # inside the measurement, so the recall is left to the pairs the scorer can line up
        # directly: none, until a run produces contradictions keyed by statement.
        found_contradictions=None,
    )
    payload = report.to_dict()
    payload["sessions"] = len(evalset.sessions)
    payload["eval_set_validated"] = True

    destination = reports or REPORTS
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"{payload['extractor_version']}.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"eval set          : {payload['eval_set']}  ({payload['sessions']} sessions)")
        print(f"precision         : {payload['precision']:.4f}  (gate 0.75)")
        print(f"recall            : {payload['recall']:.4f}  (observed, no gate)")
        print(f"provenance        : {payload['provenance_coverage']:.4f}  (gate 1.0)")
        print(f"slot coverage     : {payload['slot_coverage']:.4f}  (gate 0.80)")
        print(f"attribution       : {payload['attribution_accuracy']:.4f}  (gate 0.90)")
        print(f"contradiction     : {payload['contradiction_recall']:.4f}  (gate 0.70)")
        print(f"debatable dropped : {payload['debatable_excluded']}")
        print(f"report            : {target.relative_to(ROOT)}")
        print()
        print("P0a PASSED" if report.passed else "P0a NOT PASSED")
    return 0 if report.passed else 1


def load_labels(path: Path) -> tuple[list[Label], list[tuple[str, str]]]:
    from ams.bench import load_eval_set

    return load_eval_set(path)


def _prompt_version() -> str:
    from ams.extract import EXTRACT_PROMPT_VERSION

    return EXTRACT_PROMPT_VERSION


def _extract(
    evalset, config: Config, root: Path, *, project: str, transport: object | None = None
) -> tuple[list[Prediction], str]:
    """Run the extractor over every annotated session and collect its predictions."""
    database = open_database(Path(tempfile.mkdtemp()) / "score.sqlite3")
    try:
        store = FactStore(database)
        client = SideLlmClient(config.llm, transport=transport, db=database)  # type: ignore[arg-type]
        extractor = Extractor(client, store)
        predictions: list[Prediction] = []
        for session in evalset.sessions:
            path = root / session.file_path
            text = path.read_text(encoding="utf-8")
            for block in segment_session(text, path.stem, file_path=session.file_path):
                for stored in extractor.extract_block(block, project_id=project).stored:
                    fact = stored.fact
                    predictions.append(
                        Prediction(
                            statement=fact.statement,
                            sources=tuple(source.block_id for source in fact.sources),
                            fact_type=str(fact.fact_type),
                            attributed_to=str(fact.attributed_to),
                            subject=fact.subject_norm,
                            predicate=fact.predicate_norm,
                            object=fact.object_norm,
                            block_id=fact.sources[0].block_id if fact.sources else "",
                        )
                    )
        return predictions, extractor.prompt_version
    finally:
        database.close()


def _contradictions(store) -> set[tuple[str, str]]:
    """The store's contradictions, keyed by fact id.

    Kept for callers that have fact ids on both sides. ``score`` keys its pairs by label
    statement, and translating one into the other would be a second matching problem inside
    the measurement, so the scorer passes ``found_contradictions=None`` deliberately: the
    contradiction gate stays unmeasured until an extraction run produces pairs the labels can
    be lined up against directly.
    """
    rows = store.db.connection.execute(
        "SELECT src_fact, dst_fact FROM edges WHERE etype = 'contradicts' AND state = 'active'"
    ).fetchall()
    return {(row["src_fact"], row["dst_fact"]) for row in rows}


if __name__ == "__main__":
    raise SystemExit(main())
