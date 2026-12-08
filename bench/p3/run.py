"""P3: does the memory survive someone editing the original Markdown?

Five gates, all measured on `synthetic-v0`'s real session files:

1. **悬空边 < 5%** — after a source change and a repair, live edges still cite blocks that
   exist.
2. **墓碑保留 100%** — a deleted block tombstones the facts that cited it and deletes
   nothing. Retention is measured over the facts that cited the block, because "we
   tombstoned 40 facts" says nothing if 3 were also dropped.
3. **失配率可观测** — the mismatch rate is a number that moves when the source changes,
   and `None` (not `0.0`) when nobody read the source.
4. **重建可回滚** — a rebuild can be undone, and the derived layer is compared before and
   after rather than trusting the returned flag.
5. **修复幂等** — a second repair reports no change and leaves the same state.

Run: ``PYTHONPATH=src python bench/p3/run.py``

**How the source change is simulated.** Session files are read and segmented with the
real `ams.blocks` splitter, so every fact carries the hash and offsets of the block it
actually came from. An edit then replaces one block's hash with `block_hash(text +
suffix)` — exactly what re-segmenting an edited file produces for that block — and a
deletion removes one block from the segment map. The map is what the reconciler sees, and
mutating it directly avoids boundary renumbering, which is real but orthogonal to the
question P3 asks. Nothing here mutates the checked-in fixtures.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ams.blocks import block_hash, segment_session
from ams.consistency import RepairLevel, audit
from ams.edges import EdgeGenerator
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.provenance import BlockState, reconcile_block
from ams.rebuild import rollback
from ams.repair import operator_repair, repair
from ams.storage.db import open_database
from ams.store import FactStore, build_fact

CORPUS = ROOT / "bench" / "synth" / "data" / "synthetic-v0.json"
SESSIONS = ROOT / "bench" / "synth" / "data" / "sessions"
REPORT = ROOT / "bench" / "p3" / "reports"

PROJECT = "synthetic"
DANGLING_TARGET = 0.05


def load_corpus() -> dict:
    return json.loads(CORPUS.read_text(encoding="utf-8"))


def source_index() -> dict[str, dict]:
    """Every block of every session file, keyed by block id.

    The hash comes from the splitter, so a fact's recorded hash is the hash of the text
    that produced it — which is the only way a mismatch can mean anything.
    """
    index: dict[str, dict] = {}
    for path in sorted(SESSIONS.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        relative = path.relative_to(SESSIONS).as_posix()
        for block in segment_session(text, path.stem, file_path=relative):
            index[block.block_id] = {
                "file_path": relative,
                "block_hash": block.block_hash,
                "char_start": block.char_start,
                "char_end": block.char_end,
                "text": block.text,
            }
    return index


def seed(store: FactStore, labels: list[dict], index: dict[str, dict]) -> tuple[dict, int]:
    """Write every usable label as a fact anchored on the block it came from."""
    mapping: dict[str, str] = {}
    missing = 0
    day_of = {f"sess{number:04d}": number for number in range(100)}
    for label in labels:
        if label.get("ambiguity") == "debatable":
            continue
        block_id = label["sources"][0] if label["sources"] else ""
        block = index.get(block_id)
        if block is None:
            missing += 1
            continue
        session = block_id.split("-")[0]
        offset = day_of.get(session, 0)
        day = f"2026-12-{8 + offset:02d}" if offset < 24 else f"2027-01-{offset - 23:02d}"
        fact = build_fact(
            statement=label["statement"],
            sources=(
                FactSource(
                    file_path=block["file_path"],
                    block_id=block_id,
                    block_hash=block["block_hash"],
                    char_start=block["char_start"],
                    char_end=block["char_end"],
                ),
            ),
            project_id=PROJECT,
            fact_type=FactType(label["fact_type"]),
            attributed_to=AttributedTo(label["attributed_to"]),
            subject=label.get("subject", ""),
            predicate=label.get("predicate", ""),
            object_=label.get("object", ""),
            valid_from=day,
            entity_anchors=tuple(
                anchor for anchor in (label.get("subject", ""), label.get("object", "")) if anchor
            ),
        )
        mapping[label["synthetic_fact_id"]] = store.add(fact).fact.fact_id
    return mapping, missing


def current_of(index: dict[str, dict]) -> dict[str, BlockState]:
    return {
        block_id: BlockState(block_id=block_id, block_hash=entry["block_hash"])
        for block_id, entry in index.items()
    }


def edge_set(store: FactStore) -> set[tuple[str, str, str, str]]:
    rows = store.db.connection.execute(
        "SELECT src_fact, dst_fact, etype, state FROM edges"
    ).fetchall()
    return {(row["src_fact"], row["dst_fact"], row["etype"], row["state"]) for row in rows}


def measure() -> dict:
    """Run every P3 gate against the corpus and return the summary.

    Separated from ``main`` so ``bench/check.py`` and the tests can assert the gates without
    writing a report file. Narration is collected into ``log`` rather than printed, because a
    caller that runs this in-process wants the result, not this script's progress lines.
    """
    log: list[str] = []
    corpus = load_corpus()
    index = source_index()
    log.append(f"blocks indexed      : {len(index)}")

    with tempfile.TemporaryDirectory() as tmp:
        database = open_database(Path(tmp) / "p3.sqlite3")
        try:
            store = FactStore(database)
            mapping, missing = seed(store, corpus["labels"], index)
            EdgeGenerator(store).generate()
            log.append(f"facts seeded        : {len(mapping)}  (unmapped labels {missing})")

            current = current_of(index)
            baseline = audit(store, current=current)
            log.append(
                f"baseline            : edges {baseline.edges_active}, dangling "
                f"{baseline.dangling_edge_rate:.4f}, mismatch "
                f"{baseline.evidence_mismatch_rate}, breaches {baseline.breaches()}"
            )

            # ---- one in-place edit and one deletion, both on cited blocks
            cited = [
                row["block_id"]
                for row in database.connection.execute(
                    "SELECT DISTINCT block_id FROM fact_sources ORDER BY block_id"
                ).fetchall()
            ]
            edited_block, deleted_block = cited[0], cited[len(cited) // 2]
            edited_index = dict(index)
            edited_index[edited_block] = {
                **index[edited_block],
                "block_hash": block_hash(index[edited_block]["text"] + "（已修订）"),
                "text": index[edited_block]["text"] + "（已修订）",
            }
            edited_index.pop(deleted_block)
            after_edit = current_of(edited_index)

            reconcile_block(
                store, block_id=edited_block, current_hash=edited_index[edited_block]["block_hash"]
            )
            deleted = reconcile_block(store, block_id=deleted_block, current_hash=None)

            damaged = audit(store, current=after_edit)
            log.append(
                f"after source change : mismatch {damaged.evidence_mismatch_rate:.4f}, "
                f"tombstoned {damaged.tombstoned}, dangling {damaged.dangling_edge_rate:.4f}, "
                f"breaches {damaged.breaches()}"
            )

            # ---- gate 2: tombstone retention
            cited_facts = store.by_block(deleted_block)
            retained = sum(
                1
                for fact in cited_facts
                if store.get(fact.fact_id) is not None
                and str(store.get(fact.fact_id).visibility) == "tombstoned"
            )
            retention = retained / len(cited_facts) if cited_facts else 1.0
            log.append(
                f"tombstone retention : {retained}/{len(cited_facts)} = {retention:.4f}"
                f"  (tombstoned by triage: {len(deleted.tombstoned)})"
            )

            # ---- repair: automatic first, then operator-confirmed
            automatic = repair(store, current=after_edit)
            log.append(
                f"auto repair         : levels {[int(level) for level in automatic.attempts]}, "
                f"changed {automatic.changed}, resolved {automatic.resolved}"
            )
            operated = operator_repair(store, current=after_edit)
            repaired = audit(store, current=after_edit)
            log.append(
                f"operator repair     : levels {[int(level) for level in operated.attempts]}, "
                f"dangling {repaired.dangling_edge_rate:.4f}, "
                f"breaches {repaired.breaches()}"
            )

            # ---- gate 5: idempotence
            again = operator_repair(store, current=after_edit)
            healed = edge_set(store)
            log.append(f"second repair       : changed {again.changed}, resolved {again.resolved}")

            # ---- gate 4: rollback restores the pre-rebuild derived layer
            #
            # A rebuild has to change something for its rollback to prove anything, so the
            # derived layer is first damaged the way a bad incremental update would: a
            # batch of generated edges goes missing. Level 3 puts them back, and the
            # rollback has to take them away again.
            with database.transaction() as connection:
                connection.execute(
                    "DELETE FROM edges WHERE id IN"
                    " (SELECT id FROM edges WHERE etype = 'same_entity' LIMIT 25)"
                )
            pre_rebuild = edge_set(store)
            forced = operator_repair(store, current=after_edit, level=RepairLevel.REBUILD)
            post_rebuild = edge_set(store)
            rolled_back: dict[str, object]
            if not forced.rebuild_ids:
                rolled_back = {"ok": False, "reason": "no rebuild was recorded"}
            else:
                report = rollback(store, forced.rebuild_ids[0], reason="p3 harness check")
                rolled_back = report.as_dict()
                rolled_back["rebuild_changed_something"] = post_rebuild != pre_rebuild
                rolled_back["restores_state"] = edge_set(store) == pre_rebuild
            log.append(f"rollback            : {rolled_back}")

            # ---- the source comes back: the eligible facts must return
            restored = operator_repair(store, current=current)
            final = audit(store, current=current)
            log.append(
                f"source restored     : reactivated {restored.reactivated}, "
                f"mismatch {final.evidence_mismatch_rate}, breaches {final.breaches()}"
            )

            gates = {
                "dangling_edge_rate_below_5pct": {
                    "value": round(repaired.dangling_edge_rate, 6),
                    "target": DANGLING_TARGET,
                    "pass": repaired.dangling_edge_rate < DANGLING_TARGET,
                },
                "tombstone_retention_full": {
                    "value": round(retention, 6),
                    "target": 1.0,
                    "pass": retention == 1.0,
                },
                "mismatch_rate_observable": {
                    "value": damaged.evidence_mismatch_rate,
                    "target": "not None and moves with the source",
                    "pass": damaged.evidence_mismatch_rate is not None
                    and damaged.evidence_mismatch_rate > 0.0,
                },
                "rebuild_rolls_back": {
                    "value": bool(rolled_back.get("ok"))
                    and bool(rolled_back.get("restores_state"))
                    and bool(rolled_back.get("rebuild_changed_something")),
                    "pass": bool(rolled_back.get("ok"))
                    and bool(rolled_back.get("restores_state"))
                    and bool(rolled_back.get("rebuild_changed_something")),
                },
                "repair_idempotent": {
                    "value": not again.changed,
                    "pass": not again.changed,
                },
            }
            summary = {
                "corpus": "synthetic-v0",
                "blocks_indexed": len(index),
                "facts_seeded": len(mapping),
                "labels_unmapped": missing,
                "baseline": baseline.as_dict(),
                "after_source_change": damaged.as_dict(),
                "after_repair": repaired.as_dict(),
                "source_restored": final.as_dict(),
                "triage": {
                    "edited_block": edited_block,
                    "deleted_block": deleted_block,
                    "tombstoned": deleted.tombstoned,
                },
                "automatic_repair": automatic.as_dict(),
                "operator_repair": operated.as_dict(),
                "rollback": rolled_back,
                "gates": gates,
                "all_gates_pass": all(gate["pass"] for gate in gates.values()),
                "log": log,
            }
            return summary
        finally:
            database.close()


def main() -> int:
    summary = measure()
    for line in summary["log"]:
        print(line)
    print()
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "synthetic-v0-p3.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for name, gate in summary["gates"].items():
        mark = "PASS" if gate["pass"] else "FAIL"
        print(f"  {mark}  {name:32} {gate['value']}")
    print()
    print("all gates pass" if summary["all_gates_pass"] else "GATES FAILED")
    return 0 if summary["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
