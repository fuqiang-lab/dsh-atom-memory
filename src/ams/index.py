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
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.db: Database = store.db
        self._dim = embedding_dim or 0
        self._vec_ready = False

    # ------------------------------------------------------------------ setup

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

    def index_many(self, facts: Iterable[Fact]) -> int:
        count = 0
        for fact in facts:
            self.index_fact(fact)
            count += 1
        return count

    def remove_fact(self, fact_id: str) -> None:
        """Drop a fact's index entries. Used when a fact is physically deleted."""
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


def is_retrievable_state(fact: Fact, now: str) -> bool:
    """Default retrieval only surfaces active, valid, visible facts."""
    return (
        fact.lifecycle is Lifecycle.ACTIVE
        and fact.validity is Validity.VALID
        and fact.visibility is Visibility.NORMAL
        and not fact.is_expired(now)
    )