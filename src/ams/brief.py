"""The startup brief: what memory knows about the project a session is opening in (design §7).

A session starts with no context, and the four things that make it useful are all *derived* —
none of them is a stored summary, and each answers a different question:

* **active tasks** — what is blocked and what is ready, which is the live derivation
  :func:`ams.reflect.next_step` already owns;
* **recent work** — what was recorded lately, ordered by write time, because "what did we do
  about this" is answered by recency and not by relevance to a query nobody has asked yet;
* **one hop** — the facts directly connected to those, which is where a decision usually
  explains a task without restating it;
* **the latest checkpoint** — the one fact a compaction wrote, because after a compaction it is
  the only account of the span that no longer exists.

**Why this is not a recall query.** ``memory_recall`` answers a question and its ranking is
relevance. A brief is asked before any question exists, so ranking by similarity to the empty
string would return the corpus in insertion order and call it relevance. Recency plus the graph
is the honest ordering here, and the caller gets ids so it can look closer.

Nothing is arbitrated: contradictions are not resolved, and a section with no rows is omitted
rather than filled with a placeholder. An empty section on every startup teaches the reader to
skip the frame.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from ams.models.fact import Fact, Lifecycle, Validity, Visibility
from ams.reflect import next_step
from ams.store import FactStore

#: The fact a compaction snapshot writes. Named here because the brief is the only reader that
#: has to find it *without* an id, and a string search would match a statement that merely
#: mentions a checkpoint.
CHECKPOINT_EXTRACTOR = "hook_snapshot_v1"

DEFAULT_RECENT = 5
DEFAULT_RELATED = 5


def compose_brief(
    store: FactStore,
    project_id: str,
    *,
    recent_limit: int = DEFAULT_RECENT,
    related_limit: int = DEFAULT_RELATED,
    now: str | None = None,
) -> dict[str, object]:
    """The four sections of a startup brief, as data. Rendering belongs to the caller."""
    project = (project_id or "").strip()
    if not project:
        raise ValueError("compose_brief: project_id must not be blank")

    step = next_step(store, project, now=now)
    blocked = list(step.blocked)
    ready = list(step.ready)
    checkpoint = latest_checkpoint(store, project)
    recent = recent_facts(
        store,
        project,
        limit=recent_limit,
        exclude=(checkpoint.fact_id,) if checkpoint is not None else (),
    )
    seeds = [fact.fact_id for fact in (*blocked, *ready, *recent)]
    related = one_hop(store, project, seeds, limit=related_limit)

    return {
        "project": project,
        "active": {
            "blocked": [_row(fact) for fact in blocked],
            "ready": [_row(fact) for fact in ready],
        },
        "recent": [_row(fact) for fact in recent],
        "related": related,
        "checkpoint": _row(checkpoint) if checkpoint is not None else None,
        "counts": {
            "blocked": len(blocked),
            "ready": len(ready),
            "recent": len(recent),
            "related": len(related),
        },
    }


def latest_checkpoint(store: FactStore, project_id: str) -> Fact | None:
    """The newest compaction snapshot of this project, or ``None``.

    Read by ``extractor_version`` rather than by statement text: the statement is a signature
    meant for a human, and matching on it would find any fact that happens to quote one.
    """
    row = store.db.connection.execute(
        "SELECT * FROM facts WHERE project_id = ? AND extractor_version = ?"
        " ORDER BY recorded_at DESC, rowid DESC LIMIT 1",
        (project_id, CHECKPOINT_EXTRACTOR),
    ).fetchone()
    if row is None:
        return None
    return store._row_to_fact(row)


def recent_facts(
    store: FactStore,
    project_id: str,
    *,
    limit: int = DEFAULT_RECENT,
    exclude: Iterable[str] = (),
) -> list[Fact]:
    """Live facts of one project, newest write first.

    ``recorded_at`` and not ``valid_from``: a fact recorded today about last week is still this
    week's work, and the brief is about what the session is inheriting.
    """
    skip = tuple(exclude)
    marks = "".join(" AND id <> ?" for _ in skip)
    rows = store.db.connection.execute(
        "SELECT * FROM facts WHERE project_id = ?"
        " AND lifecycle = ? AND validity = ? AND visibility = ?"
        f"{marks} ORDER BY recorded_at DESC, rowid DESC LIMIT ?",
        (
            project_id,
            str(Lifecycle.ACTIVE),
            str(Validity.VALID),
            str(Visibility.NORMAL),
            *skip,
            max(0, int(limit)),
        ),
    ).fetchall()
    return [store._row_to_fact(row) for row in rows]


def one_hop(
    store: FactStore,
    project_id: str,
    seeds: Sequence[str],
    *,
    limit: int = DEFAULT_RELATED,
) -> list[dict[str, object]]:
    """Facts one live edge away from ``seeds``, with the edge that reaches them.

    Both directions, because ``depends_on`` points from the dependent to its dependency while
    ``refines`` points from the refinement to what it refines — a brief that only walked
    out-edges would miss half the reasons a task is where it is.

    Seeds themselves are excluded: an active task is already in the active section, and listing
    it again as "related to itself" is how a brief doubles in size without saying more.
    """
    wanted = [seed for seed in dict.fromkeys(seeds) if seed]
    if not wanted or limit <= 0:
        return []
    marks = ",".join("?" for _ in wanted)
    rows = store.db.connection.execute(
        "SELECT e.etype, e.src_fact, e.dst_fact FROM edges e"
        f" WHERE e.state = 'active' AND (e.src_fact IN ({marks}) OR e.dst_fact IN ({marks}))"
        " ORDER BY e.created_at DESC",
        (*wanted, *wanted),
    ).fetchall()

    seen = set(wanted)
    out: list[dict[str, object]] = []
    for row in rows:
        src, dst = row["src_fact"], row["dst_fact"]
        other = dst if src in seen else src
        if other in seen:
            continue
        fact = store.get(other)
        if fact is None or fact.project_id != project_id:
            continue
        # A hop is not worth taking into a fact the reader may not see: restricted, tombstoned
        # or superseded content is excluded exactly as it is in recall.
        if (
            fact.lifecycle is not Lifecycle.ACTIVE
            or fact.visibility is not Visibility.NORMAL
            or fact.validity is not Validity.VALID
        ):
            continue
        seen.add(other)
        out.append({**_row(fact), "via": str(row["etype"]), "from": src if other == dst else dst})
        if len(out) >= limit:
            break
    return out


def _row(fact: Fact) -> dict[str, object]:
    """One fact, as a brief section carries it: enough to read, plus the id to look closer."""
    return {
        "fact_id": fact.fact_id,
        "statement": fact.statement,
        "fact_type": str(fact.fact_type),
        "attributed_to": str(fact.attributed_to),
        "recorded_at": fact.recorded_at or "",
        "valid_from": fact.valid_from or "",
        "file_path": fact.sources[0].file_path if fact.sources else "",
        "block_id": fact.sources[0].block_id if fact.sources else "",
    }
