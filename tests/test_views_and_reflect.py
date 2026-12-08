"""L4 views (design §7) and the induction pipeline that fills them.

The tests are grouped by the promise each one keeps:

* §7's "no prose in L4" — a claim is a skeleton, and a finished sentence is refused;
* invariant 6 — a view is served only if the live path reproduces it, checked by replay;
* §7's 归因 discipline — repetition never upgrades a correlation into a cause.
"""

from __future__ import annotations

import pytest

from ams.errors import SchemaError
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.reflect import (
    Attribution,
    consolidate,
    consolidate_and_save,
    detect_patterns,
    generalise,
    induce_by_slot,
    inducers,
    promote,
    cluster_events,
)
from ams.storage.db import Database
from ams.store import FactStore, build_fact, record_edge
from ams.views import (
    Attribution as ViewAttribution,
    View,
    ViewCheck,
    ViewKind,
    ViewState,
    ViewStatus,
    by_kind,
    check,
    evidence_coverage,
    get,
    new_view,
    rebuild,
    retire,
    save,
    serve,
)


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
        project_id="p1",
        fact_type=fact_type,
        attributed_to=AttributedTo.USER,
        subject=subject,
        predicate=predicate,
        object_=object_,
        valid_from=day,
    )
    return store.add(fact).fact.fact_id


def _recurs(store: FactStore, days=("2026-12-08", "2026-12-09", "2026-12-10")) -> list[str]:
    """One slot that recurs — the smallest thing that can be a pattern."""
    return [
        _add(store, f"插件回归风险{index}", object_=f"o{index}", day=day)
        for index, day in enumerate(days)
    ]


def _view(store: FactStore, evidence: list[str], **overrides) -> View:
    payload = {
        "claim": "{subject} 在 {predicate} 上反复出现 {n} 次",
        "evidence_facts": evidence,
        "project_id": "p1",
        "derivation": {"project_id": "p1", "subject": "插件", "predicate": "状态"},
        "coverage_end": "2099-01-01",
        "occurrences": len(evidence),
    }
    payload.update(overrides)
    return new_view(overrides.pop("kind", ViewKind.LESSON), **payload)


# ------------------------------------------------------------ §7: no prose in L4


def test_a_view_without_a_slot_is_refused(store: FactStore) -> None:
    """A claim with no slot is a stored conclusion, not a skeleton to fill from evidence."""
    evidence = _recurs(store)
    view = _view(store, evidence, claim="插件总是有回归风险")
    with pytest.raises(SchemaError, match="skeleton"):
        save(store, view)


def test_a_view_without_evidence_is_refused(store: FactStore) -> None:
    """Invariant 5 for L4: no evidence, no claim."""
    with pytest.raises(SchemaError, match="no evidence"):
        save(store, new_view(ViewKind.LESSON, claim="{subject} 出现 {n} 次", evidence_facts=[]))


def test_saved_view_round_trips(store: FactStore) -> None:
    evidence = _recurs(store)
    view = _view(store, evidence)
    save(store, view)

    loaded = get(store, view.view_id)
    assert loaded is not None
    assert loaded.evidence_facts == tuple(evidence)
    assert loaded.claim == view.claim
    assert loaded.derivation == view.derivation
    assert loaded.status is ViewStatus.CANDIDATE


def test_single_case_cannot_be_promoted(store: FactStore) -> None:
    """§7: fewer than two occurrences is a case (个案), not a mature practice."""
    evidence = _recurs(store, days=("2026-12-08",))
    view = _view(
        store,
        evidence,
        status=ViewStatus.DEFAULT,
        maturity=3,
        attribution=ViewAttribution.CAUSAL,
    )
    assert view.status is ViewStatus.CANDIDATE
    assert view.maturity == 0
    assert view.is_single_case


# ------------------------------------------------------- invariant 6: replayable


def test_usable_view_reproduces(store: FactStore) -> None:
    evidence = _recurs(store)
    view = _view(store, evidence)
    save(store, view)

    verdict = check(store, view, inducers=inducers())
    assert verdict.state is ViewState.USABLE
    assert verdict.usable


def test_view_that_the_live_path_no_longer_produces_is_refused(store: FactStore) -> None:
    """Invariant 6: a view describes a memory state; if that state is over, so is the view."""
    evidence = _recurs(store)
    view = _view(store, evidence)
    save(store, view)

    # One of the facts stops being usable, so the live path now derives two, not three.
    store.db.connection.execute(
        "UPDATE facts SET validity = 'invalidated' WHERE id = ?", (evidence[0],)
    ).connection.commit()

    verdict = check(store, view, inducers=inducers())
    assert verdict.state is ViewState.EVIDENCE_GONE
    assert verdict.missing == (evidence[0],)


def test_replayed_evidence_mismatch_is_reported_not_served(store: FactStore) -> None:
    evidence = _recurs(store)
    view = _view(store, evidence)
    save(store, view)

    # A new observation on the same slot: the live path now derives four facts.
    _add(store, "插件回归风险新增", object_="o9", day="2026-12-11")

    verdict = check(store, view, inducers=inducers())
    assert verdict.state is ViewState.NOT_REPRODUCIBLE
    assert len(verdict.reproduced or ()) == 4


def test_unverified_is_not_the_same_as_usable(store: FactStore) -> None:
    """'We did not check' is not 'it holds'. §12's 100% gate depends on that distinction."""
    evidence = _recurs(store)
    view = _view(store, evidence)
    save(store, view)

    verdict = check(store, view, now="2026-12-11")
    assert verdict.state is ViewState.UNVERIFIABLE
    assert verdict.usable is False


def test_expired_view_falls_through(store: FactStore) -> None:
    evidence = _recurs(store)
    view = _view(store, evidence, coverage_end="2026-12-09")
    save(store, view)

    verdict = check(store, view, now="2026-12-20", inducers=inducers())
    assert verdict.state is ViewState.EXPIRED


def test_coverage_end_is_a_freshness_deadline(store: FactStore) -> None:
    """§7's "coverage_end 未超期" is about the induction being old, not the evidence.

    Reading coverage_end as "the last date of evidence" would expire every lesson the day
    after its newest fact, which makes L4 useless and re-derives content that is still true.
    """
    from ams.views import REFRESH_DAYS, freshness_end

    view = _view(store, _recurs(store), coverage_end=None)
    save(store, view)
    assert view.coverage_end == freshness_end(ViewKind.LESSON, view.consolidated_at)
    assert REFRESH_DAYS[ViewKind.LESSON] == 1
    # §7: a progress view stores a skeleton and the live path recomputes state, so its
    # cache must not outlive the day it was made.
    assert REFRESH_DAYS[ViewKind.PROGRESS] == 0


def test_retired_view_is_not_served(store: FactStore) -> None:
    evidence = _recurs(store)
    view = _view(store, evidence)
    save(store, view)
    assert retire(store, view.view_id)

    stale = get(store, view.view_id)
    assert stale is not None
    assert check(store, stale, inducers=inducers()).state is ViewState.STALE_STATUS


def test_serve_returns_none_so_the_caller_goes_live(store: FactStore) -> None:
    evidence = _recurs(store)
    save(store, _view(store, evidence, coverage_end="2026-12-01"))

    found, verdict = serve(
        store, ViewKind.LESSON, project_id="p1", now="2026-12-20", inducers=inducers()
    )
    assert found is None and verdict is None


def test_rebuild_reruns_the_induction(store: FactStore) -> None:
    evidence = _recurs(store)
    view = _view(store, evidence)
    save(store, view)
    _add(store, "插件回归风险新增", object_="o9", day="2026-12-11")

    rebuilt = rebuild(store, get(store, view.view_id), inducers=inducers())
    assert rebuilt is not None
    assert len(rebuilt.evidence_facts) == 4
    assert rebuilt.version == view.version + 1
    assert check(store, rebuilt, inducers=inducers()).usable


def test_rebuild_with_no_evidence_retires_the_view(store: FactStore) -> None:
    evidence = _recurs(store)
    view = _view(store, evidence)
    save(store, view)
    for fact_id in evidence:
        store.db.connection.execute(
            "UPDATE facts SET visibility = 'tombstoned' WHERE id = ?", (fact_id,)
        ).connection.commit()

    assert rebuild(store, get(store, view.view_id), inducers=inducers()) is None
    retired = get(store, view.view_id)
    assert retired is not None
    assert retired.status is ViewStatus.INVALID


def test_missing_inducer_is_an_error_not_a_pass(store: FactStore) -> None:
    evidence = _recurs(store)
    view = _view(store, evidence)
    save(store, view)
    verdict = check(store, view, now="2026-12-11", inducers={})
    assert verdict.state is ViewState.UNVERIFIABLE
    with pytest.raises(SchemaError):
        rebuild(store, view, inducers={})


# ------------------------------------------------------------- the induction


def test_clustering_uses_the_dedup_slot(store: FactStore) -> None:
    _recurs(store)
    _add(store, "别的主题", subject="别的", object_="x")
    clusters = cluster_events(store, project_id="p1")
    sizes = {slot.subject_norm: len(facts) for slot, facts in clusters.items()}
    assert sizes["插件"] == 3
    assert sizes["别的"] == 1


def test_single_occurrence_is_not_a_pattern(store: FactStore) -> None:
    _add(store, "一次性风险")
    assert detect_patterns(store, cluster_events(store)) == []


def test_restatements_are_one_observation(store: FactStore) -> None:
    """Same day, same slot, same object is a restatement — not a second occurrence."""
    for index in range(3):
        _add(store, f"插件风险重复{index}", object_="同一件事", day="2026-12-08")
    assert detect_patterns(store, cluster_events(store)) == []


def test_progress_facts_produce_a_skeleton_that_expires_with_the_day(store: FactStore) -> None:
    """§7: a progress view is a skeleton the live path recomputes, not a lesson.

    It exists so the third declared kind is reachable — a state the schema declares and no
    code can enter is a state that cannot be governed. Its refresh budget is zero days, so
    it is a same-day cache rather than a claim about the project.
    """
    for day in ("2026-12-08", "2026-12-09", "2026-12-10"):
        _add(
            store,
            f"插件进度{day}",
            object_=day,
            fact_type=FactType.PROGRESS,
            day=day,
        )
    patterns = detect_patterns(store, cluster_events(store))
    assert [pattern.kind for pattern in patterns] == [ViewKind.PROGRESS]

    views = consolidate(store)
    assert views[0].kind is ViewKind.PROGRESS
    assert views[0].is_single_case is False
    # ``refresh budget 0`` means the cache does not outlive the day it was made.
    assert views[0].coverage_end is not None


def test_attribution_defaults_to_speculation(store: FactStore) -> None:
    """Same-day recurrences share a date, so nothing in time orders them."""
    for index in range(2):
        _add(store, f"插件风险同日{index}", object_=f"o{index}", day="2026-12-08")
    patterns = detect_patterns(store, cluster_events(store))
    assert patterns
    assert patterns[0].attribution is Attribution.SPECULATIVE


def test_different_days_is_correlation_not_causation(store: FactStore) -> None:
    _recurs(store)
    patterns = detect_patterns(store, cluster_events(store))
    assert patterns[0].attribution is Attribution.CORRELATION


def test_only_an_asserted_edge_reaches_causal(store: FactStore) -> None:
    ids = _recurs(store)
    record_edge(store, src_fact=ids[0], dst_fact=ids[1], etype="depends_on", evidence_ref="b")
    patterns = detect_patterns(store, cluster_events(store))
    assert patterns[0].attribution is Attribution.CAUSAL


def test_speculation_never_promotes_past_candidate(store: FactStore) -> None:
    """§7: a coincidence repeated many times is still a coincidence."""
    for index in range(20):
        _add(store, f"插件风险同日{index}", object_=f"o{index}", day="2026-12-08")
    patterns = detect_patterns(store, cluster_events(store))
    assert patterns[0].occurrences == 20
    status, maturity = promote(patterns[0])
    assert status is ViewStatus.CANDIDATE
    assert maturity == 0


def test_correlation_stops_at_recommended(store: FactStore) -> None:
    for index in range(20):
        _add(store, f"插件风险{index}", object_=f"o{index}", day=f"2026-12-{index % 28 + 1:02d}")
    patterns = detect_patterns(store, cluster_events(store))
    status, _ = promote(patterns[0])
    assert status is ViewStatus.RECOMMENDED


def test_recurrence_promotes_up_the_ladder(store: FactStore) -> None:
    for index in range(3):
        _add(store, f"插件风险{index}", object_=f"o{index}", day=f"2026-12-{8 + index:02d}")
    patterns = detect_patterns(store, cluster_events(store))
    status, maturity = promote(patterns[0])
    assert status is ViewStatus.REFERENCE
    assert maturity == 1


def test_generalise_never_asserts_an_outcome(store: FactStore) -> None:
    ids = _recurs(store)
    patterns = detect_patterns(store, cluster_events(store))
    skeleton = generalise(patterns[0])
    assert "{" in skeleton and "}" in skeleton

    record_edge(store, src_fact=ids[0], dst_fact=ids[1], etype="depends_on", evidence_ref="b")
    causal = detect_patterns(store, cluster_events(store))[0]
    assert causal.attribution is Attribution.CAUSAL
    assert "依赖边" in generalise(causal)


# ------------------------------------------------------- consolidate end to end


def test_consolidate_produces_a_storable_view(store: FactStore) -> None:
    _recurs(store)
    views = consolidate(store)
    assert len(views) == 1
    save(store, views[0])
    assert check(store, views[0], inducers=inducers()).usable


def test_consolidate_and_save_is_idempotent(store: FactStore) -> None:
    """Re-running an induction updates the view instead of accumulating copies."""
    _recurs(store)
    first = consolidate_and_save(store)
    second = consolidate_and_save(store)

    assert len(first) == 1
    assert [view.view_id for view in first] == [view.view_id for view in second]
    assert len(by_kind(store, ViewKind.LESSON)) == 1
    assert get(store, first[0].view_id).version == first[0].version + 1


def test_induction_ignores_facts_the_reader_may_not_use(store: FactStore) -> None:
    ids = _recurs(store)
    store.db.connection.execute(
        "UPDATE facts SET validity = 'invalidated' WHERE id = ?", (ids[-1],)
    ).connection.commit()
    clusters = cluster_events(store)
    assert all(len(facts) == 2 for facts in clusters.values())


# --------------------------------------------------------- P4 evidence coverage


def test_evidence_coverage_is_per_kind_not_a_single_number(store: FactStore) -> None:
    """§12's 100% gate: reported per kind, because 100% over an empty table is a tautology."""
    _recurs(store)
    consolidate_and_save(store)
    report = evidence_coverage(store)

    assert report["views"] == 1
    assert report["coverage"] == 1.0
    assert report["by_kind"]["lesson"]["live_evidence"] == 1
    assert report["uncovered"] == []


def test_view_losing_its_evidence_shows_up_as_uncovered(store: FactStore) -> None:
    evidence = _recurs(store)
    save(store, _view(store, evidence))
    store.db.connection.execute(
        "UPDATE facts SET visibility = 'tombstoned' WHERE id = ?", (evidence[0],)
    ).connection.commit()

    report = evidence_coverage(store)
    assert report["coverage"] < 1.0
    assert report["uncovered"]


def test_empty_store_reports_zero_views(store: FactStore) -> None:
    report = evidence_coverage(store)
    assert report["views"] == 0
    assert report["coverage"] == 1.0


def test_view_check_is_frozen(store: FactStore) -> None:
    verdict = ViewCheck(view_id="v", state=ViewState.USABLE)
    with pytest.raises(Exception):
        verdict.state = ViewState.EXPIRED  # type: ignore[misc]


def test_induce_by_slot_without_derivation_raises(store: FactStore) -> None:
    with pytest.raises(SchemaError):
        induce_by_slot(store, {})
