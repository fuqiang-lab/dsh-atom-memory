"""L4 as a fifth recall path (§7's "view hit returns, otherwise go live").

A view is not a short-circuit, it is a channel: its evidence facts join the same RRF fusion
the other four paths feed. That keeps one ranking rule for the whole read path, and it keeps
the view honest — if its evidence is not actually relevant to the query, fusion will not
promote it above a direct lexical match.

What these tests pin:

* a query naming a view's slot reaches the view's evidence, and the telemetry says so;
* a query naming nothing the views know does *not* become "degraded" — the degradation rate
  only counts the queries a view could have answered;
* an expired or evidence-starved view degrades instead of serving stale content;
* the read path does not write unless the caller asks it to.
"""

from __future__ import annotations

import pytest

from ams.index import Indexer
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.reflect import consolidate_and_save, inducers
from ams.retrieve import Retriever, degradation_rate
from ams.storage.db import Database
from ams.store import FactStore, build_fact
from ams.views import ViewKind, by_kind, get


@pytest.fixture()
def store() -> FactStore:
    database = Database.in_memory()
    database.migrate()
    return FactStore(database)


def _add(
    store: FactStore,
    statement: str,
    *,
    subject: str = "插件",
    predicate: str = "状态",
    object_: str = "",
    fact_type: FactType = FactType.RISK,
    day: str = "2026-12-08",
    project_id: str = "p1",
) -> str:
    block = f"b{abs(hash(statement)) % 10**8}"
    fact = build_fact(
        statement=statement,
        sources=(
            FactSource(
                file_path="sessions/s1.md",
                block_id=block,
                block_hash="h",
                char_start=0,
                char_end=max(1, len(statement)),
            ),
        ),
        project_id=project_id,
        fact_type=fact_type,
        attributed_to=AttributedTo.USER,
        subject=subject,
        predicate=predicate,
        object_=object_,
        valid_from=day,
    )
    return store.add(fact).fact.fact_id


def _recurs(store: FactStore, **kwargs) -> list[str]:
    return [
        _add(store, f"插件回归风险{index}", object_=f"o{index}", day=day, **kwargs)
        for index, day in enumerate(("2026-12-08", "2026-12-09", "2026-12-10"))
    ]


def _retriever(store: FactStore) -> Retriever:
    """A retriever whose indexes are built, so the lexical paths can vote too."""
    indexer = Indexer(store)
    indexer.repair()
    return Retriever(store, indexer)


# -------------------------------------------------------------- the view channel


def test_a_query_naming_the_slot_reaches_the_views_evidence(store: FactStore) -> None:
    evidence = _recurs(store)
    consolidate_and_save(store)

    result = _retriever(store).search("插件 状态", project_id="p1")

    assert result.view_hit
    assert result.view_kind == str(ViewKind.LESSON)
    assert result.views_due == 1
    assert "view" in result.path_sizes
    returned = {hit.fact_id for hit in result.hits}
    assert set(evidence) <= returned


def test_a_query_that_names_nothing_is_not_degraded(store: FactStore) -> None:
    """§9's 查询降级率 must not rise because you asked an unrelated question."""
    _recurs(store)
    consolidate_and_save(store)

    result = _retriever(store).search("数据库连接池配置", project_id="p1")

    assert result.views_due == 0
    assert result.view_hit is False
    assert degradation_rate([result]) == 0.0


def test_a_fragment_of_the_subject_is_not_a_claim(store: FactStore) -> None:
    """The strict rule: the query must name the whole subject, not one bigram of it.

    With CJK bigrams a one-token rule looks plausible and is not: every subject containing
    插 shares a token with 插件, so a single-token overlap claimed a dozen views per query
    and then served whichever happened to sort first. A query for 插件 must not claim a view
    about 插件回归 — those are different topics.

    The subject *is* required in full, but the predicate is not: no real question says 状态.
    """
    _recurs(store, subject="插件回归")
    consolidate_and_save(store)

    fragment = _retriever(store).search("插件", project_id="p1")
    assert fragment.views_due == 0
    assert fragment.view_hit is False

    full = _retriever(store).search("插件回归", project_id="p1")
    assert full.views_due == 1
    assert full.view_hit


def test_the_predicate_need_not_be_named(store: FactStore) -> None:
    """A question names its subject; the relation is what it leaves implicit."""
    _recurs(store)
    consolidate_and_save(store)

    result = _retriever(store).search("插件 有什么风险", project_id="p1")
    assert result.views_due == 1
    assert result.view_hit


def test_degradation_rate_counts_only_queries_a_view_claimed(store: FactStore) -> None:
    _recurs(store)
    consolidate_and_save(store)
    retriever = _retriever(store)

    hit = retriever.search("插件 状态", project_id="p1")
    unrelated = retriever.search("数据库连接池配置", project_id="p1")
    assert hit.view_hit and not unrelated.view_hit
    assert degradation_rate([hit, unrelated]) == 0.0

    # Force a degradation: the only view is now expired.
    for view in by_kind(store, ViewKind.LESSON):
        store.db.connection.execute(
            "UPDATE views SET coverage_end = '2026-01-01' WHERE id = ?", (view.view_id,)
        ).connection.commit()
    expired = retriever.search("插件 状态", project_id="p1")
    assert expired.views_due == 1
    assert expired.view_hit is False
    assert "expired" in expired.view_states
    assert degradation_rate([expired]) == 1.0


def test_expired_view_does_not_serve_stale_evidence(store: FactStore) -> None:
    """§7's fall-through: a miss goes live, it does not answer from a dead induction."""
    evidence = _recurs(store)
    consolidate_and_save(store)
    view = by_kind(store, ViewKind.LESSON)[0]
    store.db.connection.execute(
        "UPDATE views SET coverage_end = '2026-01-01' WHERE id = ?", (view.view_id,)
    ).connection.commit()

    # One fact becomes unusable, so a stale view would wrongly claim it.
    store.db.connection.execute(
        "UPDATE facts SET validity = 'invalidated' WHERE id = ?", (evidence[0],)
    ).connection.commit()

    result = _retriever(store).search("插件 状态", project_id="p1")
    assert result.view_hit is False
    assert evidence[0] not in {hit.fact_id for hit in result.hits}


def test_view_whose_evidence_is_gone_degrades(store: FactStore) -> None:
    evidence = _recurs(store)
    consolidate_and_save(store)
    for fact_id in evidence:
        store.db.connection.execute(
            "UPDATE facts SET visibility = 'tombstoned' WHERE id = ?", (fact_id,)
        ).connection.commit()

    result = _retriever(store).search("插件 状态", project_id="p1")
    assert result.view_hit is False
    assert any(state == "evidence_gone" for state in result.view_states)


# ------------------------------------------------------------------- boundaries


def test_views_are_fenced_by_project(store: FactStore) -> None:
    _recurs(store, project_id="p1")
    consolidate_and_save(store)

    other = _retriever(store).search("插件 状态", project_id="p2")
    assert other.views_due == 0
    assert other.view_hit is False


def test_use_views_false_restores_the_plain_pipeline(store: FactStore) -> None:
    evidence = _recurs(store)
    consolidate_and_save(store)

    result = _retriever(store).search("插件 状态", project_id="p1", use_views=False)
    assert result.views_due == 0
    assert result.view_hit is False
    returned = {hit.fact_id for hit in result.hits}
    assert set(evidence) & returned, "the lexical paths must still work on their own"


def test_reading_does_not_write_by_default(store: FactStore) -> None:
    """A read that silently reruns an induction is a write. It has to be asked for."""
    _recurs(store)
    consolidate_and_save(store)
    view = by_kind(store, ViewKind.LESSON)[0]
    before = get(store, view.view_id).version

    _retriever(store).search("插件 状态", project_id="p1")
    assert get(store, view.view_id).version == before


def test_rebuild_views_reruns_the_induction_on_demand(store: FactStore) -> None:
    """§7 lets the live path rebuild the view; this is that, opt-in."""
    _recurs(store)
    consolidate_and_save(store)
    view = by_kind(store, ViewKind.LESSON)[0]
    store.db.connection.execute(
        "UPDATE views SET coverage_end = '2026-01-01' WHERE id = ?", (view.view_id,)
    ).connection.commit()

    result = _retriever(store).search("插件 状态", project_id="p1", rebuild_views=True)
    assert result.view_rebuilt
    assert result.view_hit
    assert get(store, view.view_id).version == view.version + 1


def test_a_second_verification_pass_agrees_with_the_served_view(store: FactStore) -> None:
    """The hot path skips the replay; the replay must still pass when asked."""
    from ams.views import check

    evidence = _recurs(store)
    consolidate_and_save(store)
    result = _retriever(store).search("插件 状态", project_id="p1")
    view = get(store, result.view_id)

    verdict = check(store, view, inducers=inducers())
    assert verdict.usable
    assert set(view.evidence_facts) == set(evidence)


def test_path_sizes_reports_the_view_channel(store: FactStore) -> None:
    _recurs(store)
    consolidate_and_save(store)
    result = _retriever(store).search("插件 状态", project_id="p1", limit=5)
    assert result.path_sizes["view"] >= 1


def test_unrelated_project_views_do_not_mask_a_missing_answer(store: FactStore) -> None:
    """With no view for this project the pipeline must behave exactly as before."""
    _recurs(store, project_id="p1")
    consolidate_and_save(store)
    _add(store, "别的项目的风险", subject="别的", project_id="p2")

    result = _retriever(store).search("别的", project_id="p2")
    assert result.views_due == 0
    assert any("别的" in hit.fact.statement for hit in result.hits if hit.fact)
