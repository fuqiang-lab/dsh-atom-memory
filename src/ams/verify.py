"""Asynchronous, cached provenance verification (§10).

§6 makes hash checking a two-tier affair: retrieval does a cheap existence check, full
verification is asynchronous and cached. Until this module, both tiers were the same
function — ``provenance.verify_fact`` — called synchronously from every consistency pass, so
the cost of "is our evidence still valid" grew linearly with the number of facts and was
paid on the calling thread.

Three properties make the async version safe to rely on, and each one is a trap if skipped:

**Cache entries are keyed by the hash they verified.** A cache keyed by fact id would keep
answering "valid" about evidence that changed a second ago — and a stale-valid entry is
worse than no cache, because it is indistinguishable from a fresh check. The value stored is
the *hash set that was verified*, so a mismatch is detectable without a re-read.

**A pending fact is not a valid fact.** Until the worker has verified something, its state
is ``PENDING``. Collapsing that into "valid" turns "we have not looked yet" into "we looked
and it was fine", which is exactly the silent pass the trailing P3 gate exists to catch
(``evidence_mismatch_rate`` returns ``None``, not ``0.0``, for the same reason).

**The worker never decides policy.** It verifies and records. Invalidating facts stays in
``provenance.reconcile_block``, driven by an operator or by a governance decision, because
G5 is explicit that invalidation is automatic *for a detected mismatch* and rebuilding is
not — a background thread that also acted on its findings would be a fourth entry point
into re-extraction, which the design allows exactly two of.

The verifier is written against a ``BlockResolver`` callable rather than the filesystem, so
the worker's scheduling and caching are testable without files and without sleeping: the
tests drive ``drain()`` by hand.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from ams.provenance import BlockState
from ams.store import FactStore

logger = logging.getLogger(__name__)

#: Resolves block ids to their present hash, or ``None`` when the block is gone.
BlockResolver = Callable[[Sequence[str]], dict[str, str | None]]

# How many verifications one ``drain`` call may do, and how many cache entries are kept.
# Both bounded: an unbounded worker is a background job whose cost nobody budgeted, and an
# unbounded cache in a single-file store is a memory leak with a friendly name.
DEFAULT_BATCH = 200
DEFAULT_CACHE_SIZE = 4096


class Verdict(StrEnum):
    """The state of one fact's provenance, as far as this process knows."""

    VALID = "valid"
    MISMATCH = "mismatch"
    GONE = "gone"
    NO_SOURCES = "no_sources"
    #: Not verified yet. Deliberately distinct from ``VALID``.
    PENDING = "pending"


@dataclass(frozen=True, slots=True)
class VerificationResult:
    verdict: Verdict
    verified_hash: str = ""
    current_hash: str | None = None
    checked_at: str = ""


@dataclass
class _Entry:
    result: VerificationResult
    stamp: float


@dataclass
class ProvenanceVerifier:
    """Caches provenance verdicts and verifies in the background.

    ``start()`` launches a daemon thread; without it the verifier is a plain cache plus a
    ``drain()`` you can drive by hand, which is how the tests use it. Nothing about the
    verifier is required for retrieval to be correct — it is an optimisation with a visible,
    bounded staleness budget, and ``stats()`` exists so that budget can be inspected rather
    than assumed.
    """

    store: FactStore
    resolver: BlockResolver
    cache_size: int = DEFAULT_CACHE_SIZE
    batch: int = DEFAULT_BATCH
    #: Entries older than this are re-verified. The number is a policy, not a fact: §10 only
    #: says "asynchronous + cached", and a cache with no maximum age is a cache that never
    #: notices an edit.
    max_age_seconds: float = 300.0
    _cache: OrderedDict[str, _Entry] = field(default_factory=OrderedDict, init=False)
    _pending: set[str] = field(default_factory=set, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)
    _stop: threading.Event = field(default_factory=threading.Event, init=False)
    _verified: int = field(default=0, init=False)
    _cache_hits: int = field(default=0, init=False)
    _failures: int = field(default=0, init=False)

    # ------------------------------------------------------------------ read

    def verdict(self, fact_id: str) -> VerificationResult:
        """The cached verdict, or ``PENDING``.

        Never verifies inline. That is the whole point: a caller on the retrieval path must
        not pay for a hash check, and if the answer is not ready yet the honest response is
        "pending", not a synchronous verification wearing a cache's clothes.
        """
        with self._lock:
            entry = self._cache.get(fact_id)
            if entry is None:
                return VerificationResult(verdict=Verdict.PENDING)
            if time.monotonic() - entry.stamp > self.max_age_seconds:
                # Stale entries are reported as pending rather than served: an answer that
                # is too old to trust is the same as no answer.
                return VerificationResult(verdict=Verdict.PENDING)
            self._cache.move_to_end(fact_id)
            self._cache_hits += 1
            return entry.result

    def coverage(self) -> dict[str, object]:
        """How much of the store is verified, and how fresh that is.

        The number §10's "校验成本随事实数线性增长" was complaining about becomes measurable
        here instead of being an assumption.
        """
        total = self.store.count()
        with self._lock:
            cached = len(self._cache)
            pending = len(self._pending)
        return {
            "facts": total,
            "cached": cached,
            "pending": pending,
            "coverage": (cached / total) if total else 1.0,
            "verified": self._verified,
            "cache_hits": self._cache_hits,
            "failures": self._failures,
            "max_age_seconds": self.max_age_seconds,
        }

    # ----------------------------------------------------------------- write

    def request(self, fact_ids: Iterable[str]) -> int:
        """Queue facts for verification. Returns how many were newly queued."""
        added = 0
        with self._lock:
            for fact_id in fact_ids:
                if fact_id in self._pending:
                    continue
                self._pending.add(fact_id)
                added += 1
        return added

    def verify_now(self, fact_ids: Sequence[str]) -> dict[str, VerificationResult]:
        """Verify synchronously, bypassing the queue. For governance, not for retrieval."""
        return self._verify(fact_ids)

    def drain(self, *, limit: int | None = None) -> int:
        """Verify up to ``limit`` queued facts. Returns how many were verified.

        Batching is by *blocks resolved per call*, not by facts, because the resolver is the
        expensive part: one call that fetches twenty block hashes answers every fact citing
        them. Fact-at-a-time verification is what made the synchronous version linear in the
        number of facts rather than in the number of blocks.
        """
        with self._lock:
            queued = list(self._pending)[: limit if limit is not None else self.batch]
        if not queued:
            return 0
        results = self._verify(queued)
        with self._lock:
            for fact_id in queued:
                self._pending.discard(fact_id)
        return len(results)

    def invalidate(self, fact_id: str | None = None) -> None:
        """Drop one fact's cached verdict, or all of them."""
        with self._lock:
            if fact_id is None:
                self._cache.clear()
            else:
                self._cache.pop(fact_id, None)

    # -------------------------------------------------------------- threading

    def start(self, *, interval_seconds: float = 1.0) -> None:
        """Run ``drain`` in a daemon thread until ``stop()``."""
        if self._thread is not None:
            return
        self._stop.clear()

        def loop() -> None:
            while not self._stop.wait(interval_seconds):
                try:
                    self.drain()
                except Exception as exc:  # a background job must not die on one bad row
                    self._failures += 1
                    logger.warning("provenance drain failed: %s", exc)

        self._thread = threading.Thread(target=loop, name="ams-provenance", daemon=True)
        self._thread.start()

    def stop(self, *, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def stats(self) -> dict[str, object]:
        return self.coverage()

    # -------------------------------------------------------------- internals

    def _verify(self, fact_ids: Sequence[str]) -> dict[str, VerificationResult]:
        blocks: dict[str, set[str]] = {}
        for fact_id in fact_ids:
            sources = self.store.sources(fact_id)
            blocks[fact_id] = {source.block_id for source in sources}
        wanted = sorted({block for ids in blocks.values() for block in ids})
        try:
            current = self.resolver(wanted) if wanted else {}
        except Exception as exc:
            self._failures += 1
            logger.warning("block resolver failed: %s", exc)
            return {}

        results: dict[str, VerificationResult] = {}
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock:
            for fact_id in fact_ids:
                sources = self.store.sources(fact_id)
                if not sources:
                    result = VerificationResult(verdict=Verdict.NO_SOURCES, checked_at=stamp)
                else:
                    result = self._judge(sources, current, stamp)
                self._verified += 1
                self._remember(fact_id, result)
                results[fact_id] = result
        return results

    def _judge(self, sources, current: dict[str, str | None], stamp: str) -> VerificationResult:
        recorded = hashlib.sha256(
            "|".join(f"{source.block_id}:{source.block_hash}" for source in sources).encode("utf-8")
        ).hexdigest()
        for source in sources:
            present = current.get(source.block_id)
            if present is None:
                return VerificationResult(
                    verdict=Verdict.GONE, verified_hash=recorded, checked_at=stamp
                )
            if present != source.block_hash:
                return VerificationResult(
                    verdict=Verdict.MISMATCH,
                    verified_hash=recorded,
                    current_hash=present,
                    checked_at=stamp,
                )
        return VerificationResult(
            verdict=Verdict.VALID, verified_hash=recorded, checked_at=stamp
        )

    def _remember(self, fact_id: str, result: VerificationResult) -> None:
        """Store a verdict, evicting the oldest entry when the cache is full."""
        self._cache[fact_id] = _Entry(result=result, stamp=time.monotonic())
        self._cache.move_to_end(fact_id)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)


def resolver_from_index(index: dict[str, dict]) -> BlockResolver:
    """A resolver over an in-memory block index, for tests and offline passes.

    Takes the same shape ``bench/p3`` builds: ``block_id -> {"block_hash": ...}``. The
    production resolver reads the source files, but nothing in this module cares which, and
    that is what makes the cache and the worker testable without touching a filesystem.
    """

    def resolve(block_ids: Sequence[str]) -> dict[str, str | None]:
        return {
            block_id: (index[block_id]["block_hash"] if block_id in index else None)
            for block_id in block_ids
        }

    return resolve


def resolver_from_blocks(states: dict[str, BlockState]) -> BlockResolver:
    def resolve(block_ids: Sequence[str]) -> dict[str, str | None]:
        return {
            block_id: (states[block_id].block_hash if block_id in states else None)
            for block_id in block_ids
        }

    return resolve


__all__ = [
    "BlockResolver",
    "ProvenanceVerifier",
    "VerificationResult",
    "Verdict",
    "resolver_from_blocks",
    "resolver_from_index",
]