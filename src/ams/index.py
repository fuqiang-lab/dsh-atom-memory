"""L3 index maintenance.

The indexes are derived, which has a consequence the code has to respect: a fact can
exist while its index entry does not (written while the indexer was down, or a rebuild
was interrupted). So indexing is *tracked* rather than assumed — ``index_state`` records
which fact has been indexed at which version, and ``repair()`` is what makes the derived
layer agree with the fact table again.

Embeddings are injected, not computed here. The system must run without a model (tests,
CI, a degraded deployment), so the index degrades to BM25 + entity instead of refusing
to start.
"""

from __future__ import annotations

import logging
import struct
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence

from ams.dedup import normalize_slot
from ams.models.fact import Fact, Lifecycle, Validity, Visibility
from ams.store import FactStore, now_iso
from ams.storage.db import Database
from ams.text import tokenize

logger = logging.getLogger(__name__)

FTS_VERSION = 1
VEC_VERSION = 1
# sqlite-vec rejects ``k`` above this with "k value in knn query too large". It is a
# property of the index rather than of any request, so ``search_vector`` clamps to it
# instead of letting a large ``limit`` turn into an exception inside one recall path.
VECTOR_MAX_K = 4096

Embedder = Callable[[Sequence[str]], Sequence[Sequence[float]]]

# §10 says "热数据内存，冷数据磁盘". Read as an LRU over *identity*, not as a copy of the
# corpus: what a recall path needs from SQLite is not the row, it is the answer to "is this
# id still worth showing?" (prune asks that once per candidate, per query) and the
# project/state facts a fused list is filtered against. Caching those two things is
# bounded, cheap to invalidate, and the only part of the read path that repeats per query.
#
# 512 entries rather than a size in bytes: an entry is a string and three flags, so the
# memory ceiling is a constant instead of a function of statement length. The cache is
# per-``Indexer`` and therefore per-process; two processes over one file each keep their
# own view, which is safe because every *write* invalidates its own entry locally and the
# facts table is the authority for anything not in the cache.
HOT_CACHE_SIZE = 512


class _HotIndex:
    """LRU of "is this fact currently retrievable" and its project.

    Deliberately not a general-purpose cache: there is no eviction policy knob, no TTL and
    no statistics beyond ``hits``/``misses``. Those would be a second configuration surface
    for a layer whose whole job is to avoid re-asking a question with a stable answer.
    """

    __slots__ = ("_capacity", "_entries", "hits", "misses")

    def __init__(self, capacity: int = HOT_CACHE_SIZE) -> None:
        if capacity < 1:
            raise ValueError("cache capacity must be at least 1")
        self._capacity = capacity
        # ``(retrievable, project_id, final)``. ``final`` says "no clock can reopen this",
        # which is what lets a hit skip the fact row instead of re-reading it to check
        # ``valid_to``.
        self._entries: OrderedDict[str, tuple[bool, str, bool]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, fact_id: str) -> tuple[bool, str, bool] | None:
        entry = self._entries.get(fact_id)
        if entry is None:
            self.misses += 1
            return None
        self._entries.move_to_end(fact_id)
        self.hits += 1
        return entry

    def put(
        self, fact_id: str, *, retrievable: bool, project_id: str, final: bool = False
    ) -> None:
        self._entries[fact_id] = (retrievable, project_id, final)
        self._entries.move_to_end(fact_id)
        while len(self._entries) > self._capacity:
            self._entries.popitem(last=False)

    def discard(self, fact_id: str) -> None:
        self._entries.pop(fact_id, None)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)

    def stats(self) -> dict[str, int]:
        return {"size": len(self._entries), "hits": self.hits, "misses": self.misses}


def pack_vector(values: Sequence[float]) -> bytes:
    """sqlite-vec takes float32 little-endian blobs."""
    return struct.pack(f"<{len(values)}f", *values)


def unpack_vector(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def _similarity(l2_distance: float) -> float:
    """Convert vec0's L2 distance to cosine similarity.

    vec0 returns L2, and the vectors AMS stores are unit-normalised, so
    ``|a - b|^2 = 2 - 2 * cos(a, b)``, i.e. ``cos = 1 - d^2 / 2``. The obvious
    ``1 / (1 + d)`` is *not* a similarity: it maps orthogonal vectors (d = √2) to 0.41,
    which is above any useful floor and makes every fact look relevant. That mistake was
    live long enough to let unrelated facts into the candidate set.
    """
    return max(-1.0, min(1.0, 1.0 - (l2_distance * l2_distance) / 2.0))


class Indexer:
    """Keeps FTS, entity postings and the vector index in step with ``facts``."""

    def __init__(
        self,
        store: FactStore,
        *,
        embedder: Embedder | None = None,
        embedding_dim: int | None = None,
        hot_cache_size: int = HOT_CACHE_SIZE,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.db: Database = store.db
        self._dim = embedding_dim or 0
        self._vec_ready = False
        # ``0`` disables the hot layer. That is a supported configuration, not a fallback:
        # ``is_retrievable`` then reads the fact table, which is what the cache is a
        # memoised version of, so both paths must agree by construction.
        self._hot = _HotIndex(hot_cache_size) if hot_cache_size > 0 else None

    # ------------------------------------------------------------------ setup

    def embed_query(self, query: str) -> list[float]:
        """Embed a query, using the model's query-side convention when it has one.

        ``Embedder`` is a plain callable and cannot express "queries and passages are
        encoded differently". BGE does exactly that — queries carry an instruction
        prefix, facts must not — so the distinction is honoured here rather than by
        asking every caller to remember which side of the index it is on. A caller
        that passed a bare callable gets the callable, which is the old behaviour.
        """
        if self.embedder is None:
            raise RuntimeError("no embedder configured")
        specialise = getattr(self.embedder, "embed_query", None)
        if specialise is not None:
            return list(specialise(query))
        return list(self.embedder([query])[0])

    def ensure_vector_table(self) -> bool:
        """Create the vec0 virtual table if embeddings are enabled.

        Returns whether vector search is available. The dimension is a runtime value, so
        the table cannot live in a migration file.

        ``rowid`` is an internal integer that cannot be read back as an id, so the fact
        id is stored in ``facts_vec`` alongside the vector: a reverse lookup by scanning
        ``facts`` was O(table) per query, which is the one thing a KNN path must not be.
        """
        if self.embedder is None:
            return False
        if self._vec_ready:
            return True
        if not self.db.try_load_vec_extension():
            logger.warning("sqlite-vec unavailable; retrieval degrades to FTS + entity")
            return False
        if self._dim <= 0:
            probe = self.embedder(["probe"])
            self._dim = len(probe[0])
        self.db.connection.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS facts_vec USING vec0("
            f"fact_id TEXT, project_id TEXT, embedding float[{self._dim}])"
        )
        self._vec_ready = True
        return True

    # ------------------------------------------------------------------ write

    def index_fact(self, fact: Fact) -> None:
        """Index one fact. Idempotent: re-indexing replaces the previous entries."""
        self._index_fts(fact)
        self._index_entities(fact)
        state = self._state(fact.fact_id)
        vec_version = state[1]
        if self.embedder is not None and self.ensure_vector_table():
            if self._index_vector(fact):
                vec_version = VEC_VERSION
        self._write_state(fact.fact_id, FTS_VERSION, vec_version)
        # The fact just written is the authority for its own verdict, so seed the hot layer
        # from it instead of leaving a stale entry behind.
        self.remember(
            fact.fact_id,
            retrievable=is_retrievable_state(fact, now_iso()),
            project_id=fact.project_id,
        )

    def index_many(self, facts: Iterable[Fact]) -> int:
        count = 0
        for fact in facts:
            self.index_fact(fact)
            count += 1
        return count

    def remove_fact(self, fact_id: str) -> None:
        """Drop a fact's index entries. Used when a fact is physically deleted."""
        self.forget(fact_id)
        with self.db.transaction() as connection:
            connection.execute("DELETE FROM facts_fts WHERE fact_id = ?", (fact_id,))
            connection.execute("DELETE FROM entity_posts WHERE fact_id = ?", (fact_id,))
            if self._vec_ready:
                connection.execute("DELETE FROM facts_vec WHERE fact_id = ?", (fact_id,))
            connection.execute("DELETE FROM index_state WHERE fact_id = ?", (fact_id,))

    # -------------------------------------------------------------- retrieval

    def search_fts(
        self,
        match: str,
        *,
        project_id: str | None = None,
        limit: int = 50,
    ) -> list[tuple[str, float]]:
        """BM25 search. Returns ``(fact_id, score)`` with higher score = better.

        FTS5's ``bm25()`` returns a *negative* number (closer to zero is better), so the
        sign is flipped here once, at the boundary. Leaving it raw would invert the
        ranking in every caller that assumes bigger-is-better.
        """
        if not match:
            return []
        query = (
            "SELECT f.fact_id, bm25(facts_fts) AS score FROM facts_fts f"
            + (" WHERE facts_fts MATCH ? AND f.project_id = ?" if project_id is not None else " WHERE facts_fts MATCH ?")
            + " ORDER BY score LIMIT ?"
        )
        params: list[object] = [match]
        if project_id is not None:
            params.append(project_id)
        params.append(limit)
        try:
            rows = self.db.connection.execute(query, params).fetchall()
        except Exception as exc:
            # A malformed MATCH expression must not take a query down; the other recall
            # paths still have something to say.
            logger.warning("fts query failed (%s): %s", match, exc)
            return []
        return [(row["fact_id"], -float(row["score"])) for row in rows]

    def search_vector(
        self,
        embedding: Sequence[float],
        *,
        project_id: str | None = None,
        limit: int = 50,
    ) -> list[tuple[str, float]]:
        """KNN search. Returns ``(fact_id, similarity)`` with higher = better.

        The project filter is pushed *into* the KNN query as a metadata constraint. KNN
        then post-filtering would return ``limit`` neighbours overall and drop most of
        them, so a fenced query would silently retrieve far fewer than asked.

        ``k`` is clamped to ``VECTOR_MAX_K``: sqlite-vec rejects a larger value outright
        ("k value in knn query too large"), so a caller asking for more than 8190 results
        used to get an ``OperationalError`` from inside the vector path rather than the
        other four paths' answers. Clamping keeps the path's contribution bounded and the
        query working — the cap is a property of the index, not of the request.
        """
        if not self._vec_ready or self._dim <= 0:
            return []
        k = min(max(1, limit), VECTOR_MAX_K)
        if project_id is None:
            rows = self.db.connection.execute(
                "SELECT fact_id, distance FROM facts_vec"
                " WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                (pack_vector(embedding), k),
            ).fetchall()
        else:
            rows = self.db.connection.execute(
                "SELECT fact_id, distance FROM facts_vec"
                " WHERE embedding MATCH ? AND k = ? AND project_id = ? ORDER BY distance",
                (pack_vector(embedding), k, project_id),
            ).fetchall()
        return [(row["fact_id"], _similarity(float(row["distance"]))) for row in rows]

    def search_entities(
        self,
        anchors: Sequence[str],
        *,
        project_id: str | None = None,
        limit: int = 50,
    ) -> list[tuple[str, float]]:
        """Entity-path recall: facts sharing an anchor, scored by overlap count.

        Anchors are normalised with the same function the index write uses. Two
        different normalisations (``.lower()`` on write, ``.strip()`` on read) would
        make a one-character difference in case silently produce zero hits.
        """
        normalised = [normalize_slot(anchor) for anchor in anchors]
        normalised = [a for a in normalised if a]
        if not normalised:
            return []
        placeholders = ",".join("?" for _ in normalised)
        query = (
            "SELECT fact_id, COUNT(*) AS hits FROM entity_posts"
            f" WHERE entity_norm IN ({placeholders})"
            + (" AND project_id = ?" if project_id is not None else "")
            + " GROUP BY fact_id ORDER BY hits DESC LIMIT ?"
        )
        params: list[object] = list(normalised)
        if project_id is not None:
            params.append(project_id)
        params.append(limit)
        return [
            (row["fact_id"], float(row["hits"]))
            for row in self.db.connection.execute(query, params).fetchall()
        ]

    # ---------------------------------------------------------------- repair

    def pending(self, *, version: int = FTS_VERSION) -> list[str]:
        """Facts whose index entry is missing or stale."""
        rows = self.db.connection.execute(
            "SELECT f.id FROM facts f LEFT JOIN index_state s ON s.fact_id = f.id"
            " WHERE s.fact_id IS NULL OR s.fts_version < ?",
            (version,),
        ).fetchall()
        return [row["id"] for row in rows]

    def repair(self, *, batch: int = 200) -> dict[str, int]:
        """Index every stale fact. Idempotent and resumable.

        A fact written while the indexer was down must not stay invisible, and a crashed
        rebuild must not leave a half-indexed table: re-running this converges.
        """
        started = now_iso()
        rebuilt = 0
        failures = 0
        while True:
            ids = self.pending()[:batch]
            if not ids:
                break
            for fact_id in ids:
                fact = self.store.get(fact_id)
                if fact is None:
                    self.remove_fact(fact_id)
                    continue
                try:
                    self.index_fact(fact)
                    rebuilt += 1
                except Exception as exc:
                    failures += 1
                    logger.error("failed to index %s: %s", fact_id, exc)
        with self.db.transaction() as connection:
            connection.execute(
                "INSERT INTO index_rebuilds (id, kind, started_at, finished_at, fact_count, result)"
                " VALUES (?,?,?,?,?,?)",
                (
                    f"i_{uuid.uuid4().hex[:16]}",
                    "full",
                    started,
                    now_iso(),
                    rebuilt,
                    "ok" if failures == 0 else f"{failures}_failures",
                ),
            )
        return {"rebuilt": rebuilt, "failures": failures}

    # ------------------------------------------------------------- internals

    def _index_fts(self, fact: Fact) -> None:
        tokens = " ".join(tokenize(fact.statement))
        with self.db.transaction() as connection:
            connection.execute("DELETE FROM facts_fts WHERE fact_id = ?", (fact.fact_id,))
            connection.execute(
                "INSERT INTO facts_fts (tokens, fact_id, project_id) VALUES (?,?,?)",
                (tokens, fact.fact_id, fact.project_id),
            )

    def _index_entities(self, fact: Fact) -> None:
        with self.db.transaction() as connection:
            connection.execute("DELETE FROM entity_posts WHERE fact_id = ?", (fact.fact_id,))
            for anchor in fact.entity_anchors:
                normalised = normalize_slot(anchor)
                if not normalised:
                    continue
                connection.execute(
                    "INSERT OR IGNORE INTO entity_posts (entity_norm, fact_id, project_id)"
                    " VALUES (?,?,?)",
                    (normalised, fact.fact_id, fact.project_id),
                )

    def _index_vector(self, fact: Fact) -> bool:
        try:
            embedding = self.embedder([fact.statement])[0]  # type: ignore[misc]
        except Exception as exc:
            logger.warning("embedding failed for %s: %s", fact.fact_id, exc)
            return False
        if len(embedding) != self._dim:
            logger.warning(
                "embedding dim %d != index dim %d for %s",
                len(embedding),
                self._dim,
                fact.fact_id,
            )
            return False
        with self.db.transaction() as connection:
            connection.execute("DELETE FROM facts_vec WHERE fact_id = ?", (fact.fact_id,))
            connection.execute(
                "INSERT INTO facts_vec (fact_id, project_id, embedding) VALUES (?,?,?)",
                (fact.fact_id, fact.project_id, pack_vector(embedding)),
            )
        return True

    def _state(self, fact_id: str) -> tuple[int, int]:
        row = self.db.connection.execute(
            "SELECT fts_version, vec_version FROM index_state WHERE fact_id = ?", (fact_id,)
        ).fetchone()
        return (int(row["fts_version"]), int(row["vec_version"])) if row else (0, 0)

    def _write_state(self, fact_id: str, fts_version: int, vec_version: int) -> None:
        with self.db.transaction() as connection:
            connection.execute(
                "INSERT INTO index_state (fact_id, fts_version, vec_version, updated_at)"
                " VALUES (?,?,?,?)"
                " ON CONFLICT(fact_id) DO UPDATE SET fts_version = excluded.fts_version,"
                " vec_version = excluded.vec_version, updated_at = excluded.updated_at",
                (fact_id, fts_version, vec_version, now_iso()),
            )

    # -------------------------------------------------------------- hot layer

    def is_retrievable(self, fact_id: str, now: str) -> bool | None:
        """Whether ``fact_id`` may be shown by default. ``None`` means "no such fact".

        This is the hot half of §10's split. ``_prune`` asks it once per candidate and a
        candidate set is drawn from five recall paths, so the same ids are re-asked within
        a query and across queries; the answer changes only when the fact is written,
        superseded, expired or governed.

        ``now`` is part of the *question*, not of the entry: an expiry that has already
        been recorded as an expired ``valid_to`` leaves the row's state unchanged, so a
        cached "retrievable" would still be true after the clock passed the deadline. The
        comparison therefore stays outside the cache, on ``valid_to``, which the entry does
        not carry. Caching a time-dependent verdict would make the fast path answer
        differently depending on when it was last asked.
        """
        if self._hot is not None:
            entry = self._hot.get(fact_id)
            if entry is not None:
                retrievable, _project, final = entry
                if not retrievable:
                    # An unsatisfiable *state* is final. No clock can reopen a tombstone,
                    # an invalidated fact or a retired one, so there is nothing left to ask.
                    return False
                if final:
                    # Remembered as unsatisfiable *and* final, which cannot both be true;
                    # treat the conservative reading and re-derive rather than trust it.
                    self._hot.discard(fact_id)
                row = self.db.connection.execute(
                    "SELECT valid_from, valid_to FROM facts WHERE id = ?", (fact_id,)
                ).fetchone()
                if row is None:
                    self._hot.discard(fact_id)
                    return None
                return _window_open(row["valid_from"], row["valid_to"], now)
            # No entry. The clock is never stored, so a fact can be *unreachable by time*
            # without its state going stale — superseded history, an expired plan. The hit
            # rate would be zero for every such fact if this path did not remember, and a
            # cache nobody can hit is a cache that only costs. So remember here too.
        row = self.db.connection.execute(
            "SELECT lifecycle, validity, visibility, project_id, valid_from, valid_to"
            " FROM facts WHERE id = ?",
            (fact_id,),
        ).fetchone()
        if row is None:
            return None
        state_ok = _state_ok(row["lifecycle"], row["validity"], row["visibility"])
        if state_ok:
            # Only an *open* state is memoised here. A closed one carries a reason the
            # cache does not: ``_prune`` counts dropped candidates by reason (expired,
            # superseded, not visible) and those counts are the 覆盖度声明, so deciding
            # "closed" without loading the fact would turn three reasons into one.
            verdict = _window_open(row["valid_from"], row["valid_to"], now)
            if verdict:
                self.remember(fact_id, retrievable=True, project_id=row["project_id"])
            return verdict
        # Closed by state, which no clock can reopen: safe to skip the row next time.
        self.remember(fact_id, retrievable=False, project_id=row["project_id"], final=True)
        return False

    def remember(
        self,
        fact_id: str,
        *,
        retrievable: bool,
        project_id: str,
        final: bool = False,
    ) -> None:
        """Record a verdict the caller already computed while holding the fact.

        ``_prune`` has the ``Fact`` in hand, so re-reading it here would double the cost the
        cache exists to remove. Callers that only have an id should use ``is_retrievable``.
        """
        if self._hot is not None:
            self._hot.put(fact_id, retrievable=retrievable, project_id=project_id, final=final)

    def forget(self, fact_id: str) -> None:
        """Drop a cached verdict. Called on every write that can change one.

        Invalidation is by id rather than by table because the cache is keyed by id and a
        wider flush would punish an unrelated write; and it happens *before* the write
        returns, so a caller cannot observe a stale verdict after its own transaction.
        """
        if self._hot is not None:
            self._hot.discard(fact_id)

    def hot_stats(self) -> dict[str, int]:
        """Size and hit/miss counts, for bench output and for tests that assert hits."""
        if self._hot is None:
            return {"size": 0, "hits": 0, "misses": 0}
        stats = self._hot.stats()
        if not stats["hits"] and not stats["misses"]:
            # Zero of both on a filled cache means "never read", not "unused": the two
            # counters only move in ``get``. Reporting it separately is what stops a
            # broken read path from looking like a healthy idle one.
            stats["entries_never_read"] = stats["size"]
        return stats


def is_retrievable_state(fact: Fact, now: str) -> bool:
    """Default retrieval only surfaces active, valid, visible facts."""
    return (
        _state_ok(fact.lifecycle, fact.validity, fact.visibility)
        and not fact.is_expired(now)
    )


def _state_ok(lifecycle, validity, visibility) -> bool:
    """The clock-free half of the verdict.

    Separate from `is_retrievable_state` because the hot layer stores exactly this part:
    the three state axes are what a write or a governance call changes, and they are the
    part that can be answered without knowing the time.
    """
    return (
        lifecycle == str(Lifecycle.ACTIVE)
        and validity == str(Validity.VALID)
        and visibility == str(Visibility.NORMAL)
    )


def _window_open(valid_from: str | None, valid_to: str | None, now: str) -> bool:
    """The clock half of the verdict, shared by both hot and cold paths.

    Extracted so the two cannot drift: a cache miss and a cache hit must answer the same
    question, and the only way to keep that true across edits is to have one implementation.
    ISO-8601 strings compare lexicographically in SQLite and in Python, which is why this
    is a string comparison rather than a parse.
    """
    if valid_to and valid_to < now:
        return False
    return not (valid_from and valid_from > now)