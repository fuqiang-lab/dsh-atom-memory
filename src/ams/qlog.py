"""Query log (§11): the data source the online metrics were missing.

§13 lists 视图命中率 / 新鲜度达标率 / 兜底延迟与质量 / 复用次数 as online metrics. None of them
can be computed from the fact table, because they are properties of *queries*: how often a
view answered, how often the live path had to, how long each took. Until this module there
was no row anywhere that recorded a query, so the whole group was unreportable — and a
metric with no data source is not "not yet measured", it is "cannot be measured".

Three decisions worth stating, because the obvious alternatives are all wrong here:

**One row per query, denormalised.** A normalised log (one row per recall path, one per
hit) would be more queryable in principle and unreadable in practice: the question is always
"for this query, what happened", and answering it would need four joins. The counts are what
actually get read.

**No hit ids.** The log records how many facts an answer contained, not which ones. Storing
the ids would make the log grow with ``limit`` per query, and the ids it would hold are
already reachable through the fact's own provenance. What the log is for is rates.

**Recording is a separate call, not a side effect of ``search``.** A retrieval is a pure
read, and a read that writes is a surprise in tests, in benchmarks, and in any caller that
runs two retrievals to compare them. ``record`` is called by whoever owns the policy —
``ams.answering.answer`` does — so the hot path stays free of write contention.

The one thing the log must never do is fail a query. Every write here swallows its own
errors after logging them: an audit trail is important enough to write and not important
enough to throw away a correct answer for.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from ams.retrieve import RetrievalResult
from ams.store import FactStore, now_iso

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class QueryRecord:
    """One logged query and the counts the online metrics need."""

    row_id: int
    at: str
    query: str
    project_id: str
    depth: int
    cross_project: bool
    recall_sizes: dict[str, int] = field(default_factory=dict)
    recall_total: int = 0
    expanded: int = 0
    pruned: int = 0
    dropped_facts: int = 0
    dropped_for: str = ""
    view_due: int = 0
    view_hit: bool = False
    filters: dict[str, object] = field(default_factory=dict)
    facts_total: int | None = None
    facts_visible: int = 0
    packed_facts: int = 0
    packed_tokens: int = 0
    cited_facts: int = 0
    degraded: tuple[str, ...] = ()
    elapsed_ms: float = 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.row_id,
            "at": self.at,
            "query": self.query,
            "project_id": self.project_id,
            "depth": self.depth,
            "cross_project": self.cross_project,
            "recall_sizes": dict(sorted(self.recall_sizes.items())),
            "recall_total": self.recall_total,
            "expanded": self.expanded,
            "pruned": self.pruned,
            "dropped_facts": self.dropped_facts,
            "dropped_for": self.dropped_for,
            "view_due": self.view_due,
            "view_hit": self.view_hit,
            "filters": self.filters,
            "facts_total": self.facts_total,
            "facts_visible": self.facts_visible,
            "packed_facts": self.packed_facts,
            "packed_tokens": self.packed_tokens,
            "cited_facts": self.cited_facts,
            "degraded": list(self.degraded),
            "elapsed_ms": round(self.elapsed_ms, 4),
        }


def record(
    store: FactStore,
    result: RetrievalResult,
    *,
    depth: int = 0,
    cross_project: bool = False,
    packed: object | None = None,
    at: str | None = None,
) -> int | None:
    """Append one query to the log. Returns the row id, or ``None`` if it could not write.

    ``packed`` is the ``PackedContext`` the query produced, when there is one: whether the
    answer was packed, and how many of its items carried a citation, are the two numbers
    that separate "the memory returned something" from "the model was given something".

    ``returning None`` instead of raising is deliberate. A log write that fails must not
    turn a correct retrieval into an error, and the failure is already visible in the
    warning.
    """
    packed_facts = packed_tokens = cited = 0
    if packed is not None:
        try:
            packed_facts = len(packed.fact_ids)  # type: ignore[attr-defined]
            packed_tokens = int(packed.tokens)  # type: ignore[attr-defined]
            cited = sum(
                1
                for item in packed.items  # type: ignore[attr-defined]
                if item.state == "fact" and item.citation
            )
        except AttributeError:  # a duck-typed context that does not have these fields
            packed_facts = packed_tokens = cited = 0

    filters = result.filters.as_dict() if result.filters else {}
    dropped = sum(item.count for item in result.dropped)
    try:
        with store.db.transaction() as connection:
            cursor = connection.execute(
                "INSERT INTO qlog (at, query, project_id, depth, cross_project, recall_sizes,"
                " recall_total, expanded, pruned, dropped_facts, dropped_for, view_due,"
                " view_hit, filters, facts_total, facts_visible, packed_facts, packed_tokens,"
                " cited_facts, degraded, elapsed_ms)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    at or now_iso(),
                    result.query,
                    (result.filters.project_id if result.filters else "") or "",
                    depth,
                    1 if cross_project else 0,
                    json.dumps(dict(sorted(result.path_sizes.items())), sort_keys=True),
                    sum(result.path_sizes.values()),
                    sum(1 for hit in result.hits if hit.expanded_from),
                    len(result.hits),
                    dropped,
                    result.dropped_for,
                    result.views_due,
                    1 if result.view_hit else 0,
                    json.dumps(filters, sort_keys=True),
                    (result.filters.total if result.filters else None),
                    (result.filters.visible if result.filters else 0),
                    packed_facts,
                    packed_tokens,
                    cited,
                    json.dumps(list(result.degraded)),
                    float(result.elapsed_ms),
                ),
            )
            return int(cursor.lastrowid or 0)
    except Exception as exc:  # a log write must never fail the query it is logging
        logger.warning("qlog write failed: %s", exc)
        return None


def recent(store: FactStore, *, limit: int = 50) -> list[QueryRecord]:
    rows = store.db.connection.execute(
        "SELECT * FROM qlog ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [_row_to_record(row) for row in rows]


def metrics(store: FactStore, *, limit: int | None = None) -> dict[str, object]:
    """The online metrics of §13, computed the way their names claim.

    Every ratio names its denominator, and a ratio with an empty denominator comes back as
    ``None`` rather than ``0.0``. The distinction is the same one ``evidence_mismatch_rate``
    makes: "no view was ever due" and "every view that was due went live" are different
    states of the world, and a 0.0 for both makes the better one indistinguishable from the
    worse one — which is how a metric ends up permanently green.

    ``limit`` restricts to the most recent *n* queries. That is the only way to read "how
    is it doing now" without a time-series store, and reading the whole log instead gives a
    number that lags reality by however long the log is.
    """
    where = ""
    params: list[object] = []
    if limit is not None:
        where = " WHERE id IN (SELECT id FROM qlog ORDER BY id DESC LIMIT ?)"
        params.append(limit)

    row = store.db.connection.execute(
        "SELECT COUNT(*) AS queries,"
        " SUM(recall_total) AS recalled,"
        " SUM(pruned) AS pruned,"
        " SUM(dropped_facts) AS dropped,"
        " SUM(view_due) AS view_due,"
        " SUM(view_hit) AS view_hits,"
        " SUM(packed_facts) AS packed_facts,"
        " SUM(cited_facts) AS cited_facts,"
        " SUM(degraded <> '[]') AS degraded_queries,"
        " AVG(elapsed_ms) AS mean_ms,"
        " MAX(elapsed_ms) AS max_ms"
        f" FROM qlog{where}",
        params,
    ).fetchone()
    queries = int(row["queries"] or 0)
    view_due = int(row["view_due"] or 0)
    packed = int(row["packed_facts"] or 0)
    filtered = int(
        store.db.connection.execute(
            f"SELECT SUM(facts_total - facts_visible) AS excluded FROM qlog{where}"
            + (" AND" if where else " WHERE")
            + " facts_total IS NOT NULL",
            params,
        ).fetchone()["excluded"]
        or 0
    )
    return {
        "queries": queries,
        "view_hit_rate": (int(row["view_hits"] or 0) / view_due) if view_due else None,
        "view_due_per_query": (view_due / queries) if queries else None,
        "citation_rate": (int(row["cited_facts"] or 0) / packed) if packed else None,
        "degraded_query_rate": (int(row["degraded_queries"] or 0) / queries) if queries else None,
        "mean_elapsed_ms": float(row["mean_ms"]) if row["mean_ms"] is not None else None,
        "max_elapsed_ms": float(row["max_ms"]) if row["max_ms"] is not None else None,
        "recall_per_query": (int(row["recalled"] or 0) / queries) if queries else None,
        "dropped_per_query": (int(row["dropped"] or 0) / queries) if queries else None,
        "fence_excluded": filtered,
        "packed_facts": packed,
        "window": limit if limit is not None else "all",
    }


def replay_inputs(store: FactStore, *, limit: int = 20) -> list[str]:
    """The recent queries themselves, for re-running a retrieval offline.

    Separate from ``metrics`` because this is the only part of the log that carries
    content: everything else is counts. A caller that wants to replay asks for it by name,
    which also makes it the one place to look when deciding whether logging queries is
    acceptable for a given deployment.
    """
    rows = store.db.connection.execute(
        "SELECT query FROM qlog ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [row["query"] for row in rows]


def truncate(store: FactStore, *, keep: int = 1000) -> int:
    """Drop all but the newest ``keep`` rows. Returns how many were removed.

    A log with no retention policy is a log that grows without bound in a single-file
    database, and the growth is invisible until the file is the problem. Deletion is by row
    count rather than by age because a quiet store should keep its history and a busy one
    should not: ``keep`` is an observation budget, not a time window.
    """
    with store.db.transaction() as connection:
        cursor = connection.execute(
            "DELETE FROM qlog WHERE id NOT IN (SELECT id FROM qlog ORDER BY id DESC LIMIT ?)",
            (max(0, keep),),
        )
        return cursor.rowcount or 0


def _row_to_record(row) -> QueryRecord:
    return QueryRecord(
        row_id=int(row["id"]),
        at=row["at"],
        query=row["query"],
        project_id=row["project_id"],
        depth=int(row["depth"]),
        cross_project=bool(row["cross_project"]),
        recall_sizes=json.loads(row["recall_sizes"] or "{}"),
        recall_total=int(row["recall_total"]),
        expanded=int(row["expanded"]),
        pruned=int(row["pruned"]),
        dropped_facts=int(row["dropped_facts"]),
        dropped_for=row["dropped_for"],
        view_due=int(row["view_due"]),
        view_hit=bool(row["view_hit"]),
        filters=json.loads(row["filters"] or "{}"),
        facts_total=row["facts_total"],
        facts_visible=int(row["facts_visible"]),
        packed_facts=int(row["packed_facts"]),
        packed_tokens=int(row["packed_tokens"]),
        cited_facts=int(row["cited_facts"]),
        degraded=tuple(json.loads(row["degraded"] or "[]")),
        elapsed_ms=float(row["elapsed_ms"]),
    )


__all__ = [
    "QueryRecord",
    "metrics",
    "recent",
    "record",
    "replay_inputs",
    "truncate",
]