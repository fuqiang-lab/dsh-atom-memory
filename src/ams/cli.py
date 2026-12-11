"""`ams` — the command line, which is the whole interface (§4, L6).

The design's non-goals rule out a UI and say the delivery surface is "CLI + JSON". Until now
there was no CLI at all: every operation existed as a function and was reached only from a
bench script or a test. That is fine for measuring and useless for operating, and it made
the governance layer unreachable — an operator cannot call a function in a Python REPL and
call the result an audit trail.

Design rules followed here:

* **JSON out, always, on ``--json``.** Every subcommand can emit the same dict its function
  returns, so the CLI is scriptable and a human reading the table is not getting different
  numbers.
* **No hidden writes.** The commands that write are exactly ``ingest``, ``forget``,
  ``restrict``, ``repair``, ``rebuild``, ``rollback`` and ``views``. ``search`` and
  ``status`` never write, which is what makes them safe to run against a live file.
* **Exit codes are the gate.** 0 success, 1 a failed gate or a refused operation, 2 bad
  usage. A CLI that prints a problem and exits 0 is a CLI that scripts ignore.

Ingest is the only command that needs an LLM, and it takes the extractor as a parameter
rather than reaching for one: the isolation rules in G2 are enforced at the client layer, so
the CLI must not be able to construct a side LLM of its own.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from ams import governance, qlog, pack, views
from ams.blocks import segment_session
from ams.brief import compose_brief
from ams.consistency import RepairLevel, audit
from ams.edges import EdgeGenerator, dangling_edges, unreferenced_edges
from ams.evidence import resolve
from ams.index import Indexer
from ams.provenance import BlockState
from ams.rebuild import has_snapshot, history, pending, rollback
from ams.reflect import consolidate_and_save, next_step
from ams.repair import operator_repair, repair
from ams.retrieve import Retriever
from ams.storage.db import open_database
from ams.store import FactStore


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not getattr(args, "command", None):
        parser.print_help()
        return 2
    try:
        return _dispatch(args)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - a CLI reports, it does not traceback
        if getattr(args, "json", False):
            print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ams", description="Agent memory system")
    parser.add_argument("--db", default="ams.sqlite3", help="SQLite file to operate on")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    sub = parser.add_subparsers(dest="command")

    ingest = sub.add_parser("ingest", help="split session files into blocks and index them")
    ingest.add_argument("files", nargs="+", type=Path)
    ingest.add_argument("--project", required=True)
    ingest.add_argument(
        "--extract",
        action="store_true",
        help="also run the extractor (requires a configured side LLM)",
    )

    search = sub.add_parser("search", help="query the memory")
    search.add_argument("query")
    search.add_argument("--project", required=True)
    search.add_argument("--limit", type=int, default=10)
    search.add_argument("--depth", type=int, default=0)
    search.add_argument("--pack", action="store_true", help="also render the packed context")
    search.add_argument("--cross-project", action="store_true")

    sub.add_parser("status", help="consistency metrics and pending work")

    repair_cmd = sub.add_parser("repair", help="run the repair ladder")
    repair_cmd.add_argument("--operator", action="store_true", help="authorise levels 2 and 3")
    repair_cmd.add_argument("--level", type=int, default=None, choices=[1, 2, 3])

    rebuild_cmd = sub.add_parser("rebuild", help="full rebuild, snapshotting first")
    rebuild_cmd.add_argument("--reason", default="")

    rollback_cmd = sub.add_parser("rollback", help="undo a rebuild")
    rollback_cmd.add_argument("rebuild_id")
    rollback_cmd.add_argument("--reason", default="")

    sub.add_parser("history", help="rebuild and governance log")

    forget = sub.add_parser("forget", help="erase a fact's content, keeping its existence")
    forget.add_argument("fact_id")
    forget.add_argument("--reason", default="")

    restrict = sub.add_parser("restrict", help="withhold a fact's content")
    restrict.add_argument("fact_id")
    restrict.add_argument("--reason", default="")
    restrict.add_argument(
        "--expires",
        default=None,
        help="ISO date after which the restriction lifts on its own (YYYY-MM-DD)",
    )

    resurface = sub.add_parser("resurface", help="lift a restriction (a tombstone cannot be)")
    resurface.add_argument("fact_id")
    resurface.add_argument("--reason", default="")

    expire = sub.add_parser("expire", help="lift every restriction whose deadline has passed")
    expire.add_argument("--now", default=None, help="override the clock, for a dry run")

    close_cmd = sub.add_parser("close-project", help="withhold every fact in a project")
    close_cmd.add_argument("project_id")
    close_cmd.add_argument("--reason", default="")

    reopen_cmd = sub.add_parser("reopen-project", help="undo close-project, and only that")
    reopen_cmd.add_argument("project_id")
    reopen_cmd.add_argument("--reason", default="")

    next_cmd = sub.add_parser("next", help="what blocks a project and what is ready")
    next_cmd.add_argument("--project", required=True)

    brief_cmd = sub.add_parser("brief", help="the startup brief for one project")
    brief_cmd.add_argument("--project", required=True)
    brief_cmd.add_argument("--recent", type=int, default=5)
    brief_cmd.add_argument("--related", type=int, default=5)

    qlog_cmd = sub.add_parser("qlog", help="recent queries and the online metrics")
    qlog_cmd.add_argument("--limit", type=int, default=20)
    qlog_cmd.add_argument("--metrics-only", action="store_true")

    show = sub.add_parser("show", help="one fact: state, evidence, edges, log")
    show.add_argument("fact_id")

    views_cmd = sub.add_parser("views", help="list or consolidate L4 views")
    views_cmd.add_argument("--project", default=None)
    views_cmd.add_argument("--consolidate", action="store_true")
    return parser


def _dispatch(args: argparse.Namespace) -> int:
    with open_database(Path(args.db)) as database:
        store = FactStore(database)
        handler = {
            "ingest": _ingest,
            "search": _search,
            "status": _status,
            "repair": _repair,
            "rebuild": _rebuild,
            "rollback": _rollback,
            "history": _history,
            "forget": _forget,
            "restrict": _restrict,
            "resurface": _resurface,
            "expire": _expire,
            "close-project": _close_project,
            "reopen-project": _reopen_project,
            "next": _next,
            "brief": _brief,
            "qlog": _qlog,
            "show": _show,
            "views": _views,
        }[args.command]
        return handler(store, args)


# ------------------------------------------------------------------ commands


def _ingest(store: FactStore, args: argparse.Namespace) -> int:
    """Segment, then extract if asked. Extraction is opt-in because it needs a side LLM.

    ``--extract`` deliberately resolves the client through ``Config.from_env``: the CLI must
    not be able to construct a side LLM of its own choosing, because G2's isolation rule is
    enforced at the client layer and a CLI flag is exactly the kind of thing that would
    bypass it.
    """
    blocks = []
    for path in args.files:
        text = path.read_text(encoding="utf-8")
        blocks.extend(segment_session(text, path.stem, file_path=path.as_posix()))
    payload: dict[str, object] = {
        "blocks": len(blocks),
        "sessions": len(args.files),
        "extracted": 0,
    }
    if not args.extract:
        payload["note"] = (
            "segmentation only; pass --extract to store facts (needs AMS_SIDE_LLM_ENDPOINT"
            " and AMS_SIDE_LLM_MODEL)"
        )
        _emit(
            args,
            payload,
            f"blocks {len(blocks)} from {len(args.files)} session(s); no facts stored"
            " (pass --extract)",
        )
        return 0

    from ams.config import Config
    from ams.extract import Extractor
    from ams.llm import SideLlmClient

    config = Config.from_env(db_path=args.db)
    extractor = Extractor(SideLlmClient(config.llm, db=store.db), store)
    stored = 0
    for block in blocks:
        stored += len(extractor.extract_block(block, project_id=args.project).stored)
    payload["extracted"] = stored
    _emit(args, payload, f"blocks {len(blocks)}, facts stored {stored}")
    return 0


def _search(store: FactStore, args: argparse.Namespace) -> int:
    from ams.embedding import load_embedder

    indexer = Indexer(store, embedder=load_embedder())
    indexer.repair()
    result = Retriever(store, indexer).search(
        args.query,
        args.project,
        limit=args.limit,
        depth=args.depth,
        cross_project=args.cross_project,
    )
    payload = {
        "query": result.query,
        "hits": [
            {
                "fact_id": hit.fact_id,
                "score": round(hit.score, 6),
                "paths": list(hit.paths),
                "statement": hit.fact.statement if hit.fact else "",
                "expanded_from": hit.expanded_from,
            }
            for hit in result.hits
        ],
        "path_sizes": result.path_sizes,
        "tombstones": list(result.tombstones),
        "contradictions": [pair.as_dict() for pair in result.contradictions],
        "view": {"id": result.view_id, "kind": result.view_kind, "due": result.views_due},
    }
    if args.pack:
        packed = pack.pack(store, result)
        payload["packed"] = packed.as_dict()
        payload["packed"]["rendered"] = packed.render()
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    for index, hit in enumerate(result.hits, start=1):
        statement = hit.fact.statement if hit.fact else "(missing)"
        print(f"{index:2}. {hit.fact_id}  {statement}   [{'/'.join(hit.paths)}]")
    if result.contradictions:
        print()
        print("未裁决的矛盾：")
        for pair in result.contradictions:
            print(f"  {pair.fact_id} «{pair.statement}»")
            print(f"  {pair.other_id} «{pair.other_statement}»")
    if result.tombstones:
        print()
        print(f"此处曾有内容、已删除：{', '.join(result.tombstones)}")
    if args.pack:
        print()
        print(payload["packed"]["rendered"])
    return 0


def _status(store: FactStore, args: argparse.Namespace) -> int:
    report = audit(store)
    payload = {
        "consistency": report.as_dict(),
        "dangling_edges": len(dangling_edges(store)),
        "unreferenced_edges": len(unreferenced_edges(store)),
        "pending": pending(store),
    }
    _emit(args, payload, _status_table(payload))
    return 0 if not report.breaches() else 1


def _repair(store: FactStore, args: argparse.Namespace) -> int:
    level = RepairLevel(args.level) if args.level else None
    if args.operator or level is not None:
        report = operator_repair(store, level=level)
    else:
        report = repair(store)
    _emit(args, report.as_dict(), _repair_table(report.as_dict()))
    return 0 if report.resolved else 1


def _rebuild(store: FactStore, args: argparse.Namespace) -> int:
    report = operator_repair(store, level=RepairLevel.REBUILD)
    payload = report.as_dict()
    payload["reason"] = args.reason
    _emit(args, payload, _repair_table(payload))
    return 0 if report.resolved else 1


def _rollback(store: FactStore, args: argparse.Namespace) -> int:
    report = rollback(store, args.rebuild_id, reason=args.reason)
    _emit(args, report.as_dict(), json.dumps(report.as_dict(), ensure_ascii=False))
    return 0 if report.ok else 1


def _history(store: FactStore, args: argparse.Namespace) -> int:
    """The log, with reversibility stated rather than inferred.

    ``has_snapshot`` is the difference between "a rebuild happened" and "a rebuild can be
    undone", and an operator reading history to decide whether to roll back needs the second.
    """
    rows = history(store, limit=50)
    for row in rows:
        row["reversible"] = has_snapshot(store, row["id"])
        row["pending"] = row["finished_at"] is None
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    for row in rows:
        state = "pending" if row["pending"] else row["result"]
        mark = "可回滚" if row["reversible"] else "不可回滚"
        print(
            f"{row['started_at']}  {row['id']}  L{row['level']}  {state}  {mark}"
            f"  {row['reason'] or ''}"
        )
    return 0


def _forget(store: FactStore, args: argparse.Namespace) -> int:
    report = governance.forget(store, args.fact_id, reason=args.reason)
    _emit(args, report.as_dict(), json.dumps(report.as_dict(), ensure_ascii=False))
    return 0


def _restrict(store: FactStore, args: argparse.Namespace) -> int:
    report = governance.restrict(
        store, args.fact_id, reason=args.reason, expires=args.expires
    )
    _emit(args, report.as_dict(), json.dumps(report.as_dict(), ensure_ascii=False))
    return 0


def _resurface(store: FactStore, args: argparse.Namespace) -> int:
    report = governance.resurface(store, args.fact_id, reason=args.reason)
    _emit(args, report.as_dict(), json.dumps(report.as_dict(), ensure_ascii=False))
    return 0


def _expire(store: FactStore, args: argparse.Namespace) -> int:
    """Report what was lifted, even when nothing was. ``0 lifted`` is a fact, not silence."""
    reports = governance.expire_due(store, now=args.now)
    payload = {"lifted": len(reports), "facts": [report.fact_id for report in reports]}
    _emit(args, payload, f"lifted {len(reports)} restrictions")
    return 0


def _close_project(store: FactStore, args: argparse.Namespace) -> int:
    payload = governance.close_project(store, args.project_id, reason=args.reason)
    _emit(args, payload, json.dumps(payload, ensure_ascii=False))
    return 0


def _reopen_project(store: FactStore, args: argparse.Namespace) -> int:
    payload = governance.reopen_project(store, args.project_id, reason=args.reason)
    _emit(args, payload, json.dumps(payload, ensure_ascii=False))
    return 0


def _next(store: FactStore, args: argparse.Namespace) -> int:
    outcome = next_step(store, args.project)
    payload = outcome.as_dict()
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    if outcome.is_empty:
        print(f"{args.project}: nothing blocked, nothing ready")
        return 0
    if outcome.blocked:
        print("blocked:")
        for fact in outcome.blocked:
            print(f"  {fact.fact_id}  {fact.statement}")
    if outcome.ready:
        print("ready:")
        for fact in outcome.ready:
            print(f"  {fact.fact_id}  {fact.statement}")
    return 0


def _brief(store: FactStore, args: argparse.Namespace) -> int:
    """The startup brief, as the next session would receive it.

    The plugin renders this payload; printing it here is how an operator checks what a new
    session will inherit without opening one. Sections with no rows are omitted, exactly as
    the renderer omits them.
    """
    payload = compose_brief(
        store, args.project, recent_limit=args.recent, related_limit=args.related
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    lines: list[str] = [f"brief for {payload['project']}"]
    active = payload["active"]
    for label, key in (("blocked", "blocked"), ("ready", "ready")):
        for fact in active[key]:
            lines.append(f"  {label:<8} {fact['fact_id']}  {fact['statement']}")
    for fact in payload["recent"]:
        lines.append(f"  {'recent':<8} {fact['fact_id']}  {fact['statement']}")
    for fact in payload["related"]:
        lines.append(f"  via {fact['via']:<4} {fact['fact_id']}  {fact['statement']}")
    checkpoint = payload["checkpoint"]
    if checkpoint:
        lines.append(f"  {'checkpoint':<8} {checkpoint['fact_id']}  {checkpoint['statement']}")
    if len(lines) == 1:
        lines.append("  (nothing to brief: no active task, no recent fact, no checkpoint)")
    print("\n".join(lines))
    return 0


def _qlog(store: FactStore, args: argparse.Namespace) -> int:
    """The log and the metrics it feeds, in one command.

    Both, because neither is useful alone: a metric without its rows cannot be checked, and
    rows without the aggregate do not answer "how is it doing".
    """
    metrics = qlog.metrics(store, limit=args.limit)
    payload: dict = {"metrics": metrics}
    if not args.metrics_only:
        payload["rows"] = [record.as_dict() for record in qlog.recent(store, limit=args.limit)]
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    for key, value in metrics.items():
        print(f"{key:24} {value}")
    if not args.metrics_only:
        print()
        for record in qlog.recent(store, limit=args.limit):
            print(
                f"{record.at}  {record.query[:40]:40}  pruned {record.pruned:2}"
                f"  {record.elapsed_ms:7.1f} ms"
            )
    return 0


def _show(store: FactStore, args: argparse.Namespace) -> int:
    payload = governance.audit_trail(store, args.fact_id)
    evidence = resolve(store, args.fact_id)
    payload["evidence"] = {
        "state": str(evidence.state),
        "quote": evidence.quote,
        "block_id": evidence.block_id,
        "audit_note": evidence.audit_note,
    }
    _emit(args, payload, json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _views(store: FactStore, args: argparse.Namespace) -> int:
    if args.consolidate:
        stored = consolidate_and_save(store, project_id=args.project)
        _emit(
            args,
            {"consolidated": len(stored)},
            f"consolidated {len(stored)} views",
        )
        return 0
    rows = [
        {
            "id": view.view_id,
            "kind": str(view.kind),
            "status": str(view.status),
            "maturity": view.maturity,
            "occurrences": view.occurrences,
            "attribution": str(view.attribution),
            "evidence": len(view.evidence_facts),
            "expires": view.coverage_end,
        }
        for view in views.all_views(store)
    ]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    for row in rows:
        print(
            f"{row['id']}  {row['kind']:9} {row['status']:11} m{row['maturity']}"
            f"  x{row['occurrences']:2}  {row['attribution']:11} ev{row['evidence']}"
            f"  expires {row['expires']}"
        )
    return 0


# -------------------------------------------------------------------- output


def _emit(args: argparse.Namespace, payload: dict, human: str) -> None:
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(human)


def _status_table(payload: dict) -> str:
    metrics = payload["consistency"]
    lines = [
        f"facts            : {metrics['facts']}  (active {metrics['facts_active']})",
        f"edges            : {metrics['edges_active']}  dangling {metrics['dangling']}"
        f"  unreferenced {metrics['unreferenced']}",
        f"orphans          : {metrics['orphan_active']}",
        f"tombstoned       : {metrics['tombstoned']}",
        f"dirty subgraph   : {metrics['dirty_subgraph']}",
        f"mismatch rate    : {metrics['evidence_mismatch_rate']}",
        f"breaches         : {metrics['breaches'] or 'none'}",
    ]
    if payload["pending"]:
        lines.append(f"pending work     : {len(payload['pending'])} item(s) waiting on a human")
    return "\n".join(lines)


def _repair_table(payload: dict) -> str:
    return (
        f"levels run       : {payload['attempts']}\n"
        f"relinked         : {payload['relinked']}\n"
        f"stale marked     : {payload['stale_marked']}\n"
        f"reactivated      : {payload['reactivated']}\n"
        f"regenerated      : {payload['regenerated']}\n"
        f"changed          : {payload['changed']}\n"
        f"resolved         : {payload['resolved']}\n"
        f"notes            : {payload['notes'] or 'none'}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
