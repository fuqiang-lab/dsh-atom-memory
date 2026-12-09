"""``answering.answer`` and ``verify.ProvenanceVerifier``: the two layers a caller touches.

Both exist to keep a decision in one place. ``answer`` so that the CLI, the bench and the
plugin cannot each compose search/pack/log slightly differently; the verifier so that "is
our evidence still valid" stops being a synchronous cost paid on every consistency pass.
"""

from __future__ import annotations

import pytest

from ams import qlog
from ams.answering import answer
from ams.models.fact import FactSource, FactType
from ams.storage.db import Database
from ams.store import FactStore, build_fact
from ams.verify import ProvenanceVerifier, Verdict, resolver_from_index


@pytest.fixture()
def store() -> FactStore:
    database = Database.in_memory()
    database.migrate()
    return FactStore(database)


def _add(store: FactStore, statement: str, *, subject: str = "插件", block: str = "b1",
         block_hash: str = "h") -> str:
    fact = build_fact(
        statement=statement,
        sources=(FactSource(file_path="s.md", block_id=block, block_hash=block_hash,
                            char_start=0, char_end=max(1, len(statement))),),
        project_id="p1",
        fact_type=FactType.PLAN,
        subject=subject,
        predicate="计划",
        object_=statement,
        valid_from="2026-12-08",
    )
    return store.add(fact).fact.fact_id


# --------------------------------------------------------------------- answer


def test_answer_returns_a_context_and_a_log_row(store: FactStore) -> None:
    _add(store, "插件计划周四上线")
    result = answer(store, "插件上线", "p1")

    assert result.context.fact_ids
    assert result.logged is not None
    assert qlog.metrics(store)["queries"] == 1
    # The rendered context is a *citation* line, not the statement: packing quotes the
    # source block, and the block resolver has no source files in this fixture.
    assert result.context.fact_ids[0] in result.text


def test_answer_logs_by_default_and_can_be_told_not_to(store: FactStore) -> None:
    """A bench that runs two retrievals to compare them must not double-log."""
    _add(store, "插件计划周四上线")
    answer(store, "插件上线", "p1")
    answer(store, "插件上线", "p1", log=False)
    assert qlog.metrics(store)["queries"] == 1


def test_answer_builds_its_own_index_when_none_is_passed(store: FactStore) -> None:
    """The caller who has never heard of ``Indexer`` still gets an answer."""
    _add(store, "插件计划周四上线")
    assert answer(store, "插件上线", "p1").context.fact_ids


def test_answer_serialises_for_a_plugin_boundary(store: FactStore) -> None:
    _add(store, "插件计划周四上线")
    payload = answer(store, "插件上线", "p1").as_dict()
    assert payload["query"] == "插件上线"
    assert payload["facts"] == list(answer(store, "插件上线", "p1", log=False).facts)


def test_answer_reports_coverage_it_is_empty_text_when_nothing_was_withheld(
    store: FactStore,
) -> None:
    _add(store, "插件计划周四上线")
    assert answer(store, "插件上线", "p1").coverage_line == ""


# ---------------------------------------------------------------- verify


def test_an_unverified_fact_is_pending_not_valid(store: FactStore) -> None:
    """ "We have not looked yet" and "we looked and it was fine" are different claims."""
    fact_id = _add(store, "插件计划周四上线")
    verifier = ProvenanceVerifier(store=store, resolver=resolver_from_index({}))
    assert verifier.verdict(fact_id).verdict is Verdict.PENDING


def test_draining_verifies_and_caches(store: FactStore) -> None:
    fact_id = _add(store, "插件计划周四上线", block="b1", block_hash="h")
    verifier = ProvenanceVerifier(store=store, resolver=resolver_from_index({"b1": {"block_hash": "h"}}))

    verifier.request([fact_id])
    assert verifier.drain() == 1
    assert verifier.verdict(fact_id).verdict is Verdict.VALID
    # The second read is a cache hit, not a second resolution.
    before = verifier.coverage()["cache_hits"]
    assert verifier.verdict(fact_id).verdict is Verdict.VALID
    assert verifier.coverage()["cache_hits"] == before + 1


def test_a_changed_block_is_a_mismatch(store: FactStore) -> None:
    fact_id = _add(store, "插件计划周四上线", block="b1", block_hash="h")
    verifier = ProvenanceVerifier(store=store, resolver=resolver_from_index({"b1": {"block_hash": "different"}}))
    verifier.request([fact_id])
    verifier.drain()
    assert verifier.verdict(fact_id).verdict is Verdict.MISMATCH


def test_a_vanished_block_is_gone(store: FactStore) -> None:
    fact_id = _add(store, "插件计划周四上线", block="b1", block_hash="h")
    verifier = ProvenanceVerifier(store=store, resolver=resolver_from_index({}))
    verifier.request([fact_id])
    verifier.drain()
    assert verifier.verdict(fact_id).verdict is Verdict.GONE


def test_a_stale_entry_is_pending_not_served(store: FactStore) -> None:
    """An answer too old to trust is the same as no answer."""
    fact_id = _add(store, "插件计划周四上线", block="b1", block_hash="h")
    verifier = ProvenanceVerifier(
        store=store, resolver=resolver_from_index({"b1": {"block_hash": "h"}}), max_age_seconds=0.0
    )
    verifier.verify_now([fact_id])
    assert verifier.verdict(fact_id).verdict is Verdict.PENDING


def test_invalidation_drops_the_verdict(store: FactStore) -> None:
    fact_id = _add(store, "插件计划周四上线", block="b1", block_hash="h")
    verifier = ProvenanceVerifier(store=store, resolver=resolver_from_index({"b1": {"block_hash": "h"}}))
    verifier.verify_now([fact_id])
    verifier.invalidate(fact_id)
    assert verifier.verdict(fact_id).verdict is Verdict.PENDING


def test_a_failing_resolver_does_not_raise(store: FactStore) -> None:
    fact_id = _add(store, "插件计划周四上线")

    def boom(blocks):
        raise RuntimeError("filesystem is gone")

    verifier = ProvenanceVerifier(store=store, resolver=boom)
    verifier.request([fact_id])
    assert verifier.drain() == 0
    assert verifier.stats()["failures"] >= 1


def test_verification_never_decides_policy(store: FactStore) -> None:
    """Verifying records a verdict. Invalidating stays with ``provenance.reconcile_block``."""
    fact_id = _add(store, "插件计划周四上线", block="b1", block_hash="h")
    verifier = ProvenanceVerifier(store=store, resolver=resolver_from_index({"b1": {"block_hash": "changed"}}))
    verifier.verify_now([fact_id])

    assert verifier.verdict(fact_id).verdict is Verdict.MISMATCH
    assert store.get(fact_id).validity.value == "valid"


def test_coverage_reports_how_much_is_verified(store: FactStore) -> None:
    a = _add(store, "插件计划周四上线", block="b1", block_hash="h")
    _add(store, "调度器改用 grpc", subject="调度器", block="b2", block_hash="h")
    verifier = ProvenanceVerifier(store=store, resolver=resolver_from_index({"b1": {"block_hash": "h"}}))
    verifier.verify_now([a])

    coverage = verifier.coverage()
    assert coverage["facts"] == 2
    assert coverage["cached"] == 1
    assert coverage["coverage"] == 0.5
