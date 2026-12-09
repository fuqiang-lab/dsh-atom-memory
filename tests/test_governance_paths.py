"""The four forgetting paths of §11, and §7's "what is next" — both served live.

§11 lists TTL, expiry, sensitive deletion and project closure. Two of them existed; the two
added here are the ones with a *reversible* half, and reversibility is the whole difficulty:
a restriction that lifts must know why it was placed, or the operation that lifts it cannot
tell its own work from someone else's.
"""

from __future__ import annotations

import pytest

from ams import governance
from ams.models.fact import FactSource, FactType
from ams.reflect import MOVABLE_TYPES, next_step
from ams.storage.db import Database
from ams.store import FactStore, build_fact, record_edge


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
    project_id: str = "p1",
    fact_type: FactType = FactType.PLAN,
) -> str:
    fact = build_fact(
        statement=statement,
        sources=(FactSource(file_path="s.md", block_id="b1", block_hash="h", char_start=0,
                            char_end=max(1, len(statement))),),
        project_id=project_id,
        fact_type=fact_type,
        subject=subject,
        predicate="计划",
        object_=statement,
        valid_from="2026-12-08",
    )
    return store.add(fact).fact.fact_id


def _visibility(store: FactStore, fact_id: str) -> str:
    return store.get(fact_id).visibility.value


def _reason(store: FactStore, fact_id: str) -> str:
    return store.db.connection.execute(
        "SELECT visibility_reason FROM facts WHERE id = ?", (fact_id,)
    ).fetchone()[0]


# ------------------------------------------------------------------- restrict


def test_a_restriction_records_why(store: FactStore) -> None:
    """Without the reason, ``reopen_project`` cannot recognise its own work."""
    fact_id = _add(store, "插件计划周四上线")
    report = governance.restrict(store, fact_id, reason="contains a secret", actor="ops")

    assert report.before.value == "normal"
    assert report.after.value == "restricted"
    assert _reason(store, fact_id).startswith("restrict by ops:")
    assert "secret" in _reason(store, fact_id)


def test_a_restriction_can_be_lifted(store: FactStore) -> None:
    """``restricted -> normal`` is legal precisely because TTL has to be able to lift it."""
    fact_id = _add(store, "插件计划周四上线")
    governance.restrict(store, fact_id, reason="temporary")
    governance.resurface(store, fact_id, reason="no longer sensitive")

    assert _visibility(store, fact_id) == "normal"
    assert _reason(store, fact_id) == ""


def test_a_tombstone_is_terminal(store: FactStore) -> None:
    """Un-deleting content is a new fact with new provenance, not a state flip."""
    fact_id = _add(store, "插件计划周四上线")
    governance.forget(store, fact_id, reason="user asked")
    with pytest.raises(Exception):
        governance.resurface(store, fact_id)


def test_repeating_a_governance_action_is_not_a_second_decision(store: FactStore) -> None:
    fact_id = _add(store, "插件计划周四上线")
    governance.restrict(store, fact_id, reason="secret")
    again = governance.restrict(store, fact_id, reason="secret")

    assert again.already is True
    # Governance decisions land in ``rebuild_log`` (see ``_log``), scoped by fact id.
    entries = store.db.connection.execute(
        "SELECT COUNT(*) FROM rebuild_log WHERE scope = ?", (fact_id,)
    ).fetchone()[0]
    assert entries == 1


# ------------------------------------------------------------------------ TTL


def test_a_deadline_is_stored_not_computed_at_read_time(store: FactStore) -> None:
    """A duration relative to read time makes the same script behave differently each run."""
    fact_id = _add(store, "插件计划周四上线")
    governance.restrict(store, fact_id, reason="temporary", expires="2026-12-31")

    assert "until=2026-12-31" in _reason(store, fact_id)


def test_expire_due_lifts_a_passed_deadline(store: FactStore) -> None:
    fact_id = _add(store, "插件计划周四上线")
    governance.restrict(store, fact_id, reason="temporary", expires="2026-12-01")

    lifted = governance.expire_due(store, now="2026-12-08T00:00:00Z")
    assert [report.fact_id for report in lifted] == [fact_id]
    assert _visibility(store, fact_id) == "normal"


def test_expire_due_leaves_a_future_deadline_alone(store: FactStore) -> None:
    fact_id = _add(store, "插件计划周四上线")
    governance.restrict(store, fact_id, reason="temporary", expires="2027-01-01")

    assert governance.expire_due(store, now="2026-12-08T00:00:00Z") == []
    assert _visibility(store, fact_id) == "restricted"


def test_expire_due_never_lifts_a_forget(store: FactStore) -> None:
    """A deletion has no deadline to reach, so the TTL pass must not touch it."""
    fact_id = _add(store, "插件计划周四上线")
    governance.forget(store, fact_id, reason="user asked")

    assert governance.expire_due(store, now="2099-01-01T00:00:00Z") == []
    assert _visibility(store, fact_id) == "tombstoned"


def test_expire_due_is_idempotent(store: FactStore) -> None:
    fact_id = _add(store, "插件计划周四上线")
    governance.restrict(store, fact_id, reason="temporary", expires="2026-12-01")
    assert len(governance.expire_due(store, now="2026-12-08T00:00:00Z")) == 1
    assert governance.expire_due(store, now="2026-12-08T00:00:00Z") == []


# ----------------------------------------------------------- project closure


def test_closing_a_project_restricts_all_of_it(store: FactStore) -> None:
    first = _add(store, "插件计划周四上线")
    second = _add(store, "插件计划周五上线", subject="插件2")
    other = _add(store, "调度器改用 grpc", subject="调度器", project_id="p2")

    outcome = governance.close_project(store, "p1", reason="project ended")
    assert outcome["restricted"] == 2
    assert _visibility(store, first) == "restricted"
    assert _visibility(store, second) == "restricted"
    # Another project is not the caller's business.
    assert _visibility(store, other) == "normal"


def test_closing_a_project_is_one_change_set(store: FactStore) -> None:
    """A half-closed project is worse than an open one: some answers look trustworthy."""
    _add(store, "插件计划周四上线")
    _add(store, "插件计划周五上线", subject="插件2")
    governance.close_project(store, "p1", reason="project ended")

    remaining = store.db.connection.execute(
        "SELECT COUNT(*) FROM facts WHERE project_id = 'p1' AND visibility = 'normal'"
    ).fetchone()[0]
    assert remaining == 0


def test_reopening_lifts_only_the_closure(store: FactStore) -> None:
    """A fact restricted for its own reason must stay restricted when the project reopens."""
    closed = _add(store, "插件计划周四上线")
    personal = _add(store, "插件计划周五上线", subject="插件2")
    governance.restrict(store, personal, reason="contains a secret")

    governance.close_project(store, "p1", reason="project ended")
    outcome = governance.reopen_project(store, "p1", reason="project resumed")

    assert outcome["reopened"] == 1
    assert _visibility(store, closed) == "normal"
    assert _visibility(store, personal) == "restricted"
    assert "secret" in _reason(store, personal)


def test_recurring_edges_come_back_with_the_project(store: FactStore) -> None:
    seed = _add(store, "调度器改用 grpc", subject="调度器")
    neighbour = _add(store, "proto 定义需要评审", subject="proto")
    record_edge(store, src_fact=seed, dst_fact=neighbour, etype="depends_on")

    governance.close_project(store, "p1", reason="project ended")
    governance.reopen_project(store, "p1", reason="project resumed")

    states = {
        row[0]
        for row in store.db.connection.execute(
            "SELECT state FROM edges WHERE src_fact = ?", (seed,)
        ).fetchall()
    }
    assert "stale" not in states


# ------------------------------------------------------------- next step (§7)


def test_next_step_lists_blocked_and_ready(store: FactStore) -> None:
    blocker = _add(store, "等评审通过", subject="评审", fact_type=FactType.BLOCKER)
    ready = _add(store, "实现检索缓存", subject="缓存", fact_type=FactType.PLAN)

    outcome = next_step(store, "p1")
    assert [fact.fact_id for fact in outcome.blocked] == [blocker]
    assert [fact.fact_id for fact in outcome.ready] == [ready]


def test_next_step_ignores_dead_facts(store: FactStore) -> None:
    """Reporting an escaped blocker as current is the most misleading answer possible."""
    fact_id = _add(store, "等评审通过", subject="评审", fact_type=FactType.BLOCKER)
    store.db.connection.execute(
        "UPDATE facts SET valid_to = '2020-01-01T00:00:00Z' WHERE id = ?", (fact_id,)
    )
    assert next_step(store, "p1").is_empty


def test_a_dependency_makes_work_not_ready(store: FactStore) -> None:
    """``A depends_on B`` is an edge from A to B, so B is the one with an inbound edge.

    The direction is asserted here rather than assumed: the first version of this test
    declared the edge backwards and then failed against correct code, and a "next step"
    answer that gets the direction wrong tells the reader to start with the thing that is
    blocked.
    """
    prerequisite = _add(store, "实现 grpc 客户端", subject="客户端", fact_type=FactType.PLAN)
    dependent = _add(store, "接入调度器", subject="调度器", fact_type=FactType.PLAN)
    record_edge(store, src_fact=dependent, dst_fact=prerequisite, etype="depends_on")

    ready = [fact.fact_id for fact in next_step(store, "p1").ready]
    assert prerequisite not in ready
    assert dependent in ready


def test_a_risk_is_not_a_blocker_unless_something_depends_on_it(store: FactStore) -> None:
    """Otherwise the answer is a copy of the fact table, which is not an answer."""
    risk = _add(store, "上游可能延期", subject="上游", fact_type=FactType.RISK)
    grounded = _add(store, "依赖未定的接口", subject="接口", fact_type=FactType.RISK)
    work = _add(store, "接入接口", subject="接入", fact_type=FactType.PLAN)
    # ``work`` depends on ``grounded``, so ``grounded`` is what something waits for.
    record_edge(store, src_fact=work, dst_fact=grounded, etype="depends_on")

    blocked = {fact.fact_id for fact in next_step(store, "p1").blocked}
    assert risk not in blocked
    assert grounded in blocked


def test_next_step_is_scoped_to_one_project(store: FactStore) -> None:
    _add(store, "实现检索缓存", subject="缓存", project_id="p2")
    assert next_step(store, "p1").is_empty


def test_next_step_is_stable_across_calls(store: FactStore) -> None:
    """A list that reshuffles between two identical calls is one nobody trusts."""
    for index in range(5):
        _add(store, f"实现步骤{index}", subject=f"步骤{index}", fact_type=FactType.PLAN)
    first = [fact.fact_id for fact in next_step(store, "p1").ready]
    second = [fact.fact_id for fact in next_step(store, "p1").ready]
    assert first == second


def test_next_step_carries_its_evidence(store: FactStore) -> None:
    """An answer with no fact ids is a claim the reader cannot check."""
    fact_id = _add(store, "实现检索缓存", subject="缓存", fact_type=FactType.PLAN)
    assert next_step(store, "p1").evidence == (fact_id,)


def test_next_step_serialises_for_a_plugin_boundary(store: FactStore) -> None:
    _add(store, "实现检索缓存", subject="缓存", fact_type=FactType.PLAN)
    payload = next_step(store, "p1").as_dict()
    assert payload["project_id"] == "p1"
    assert payload["ready"][0]["statement"] == "实现检索缓存"


def test_movable_types_are_the_three_that_can_be_next(store: FactStore) -> None:
    assert frozenset({FactType.PLAN, FactType.PROGRESS, FactType.DECISION}) == MOVABLE_TYPES
