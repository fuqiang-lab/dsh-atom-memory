"""TaskQueue + Worker 测试（§10.1 异步、A2 重启重放、退避重排）。"""

from __future__ import annotations

import pytest

from ams.config import Config
from ams.errors import LLMUnavailableError
from ams.queue import TaskQueue
from ams.scope import Scope
from ams.storage import Database
from ams.worker import (
    TASK_ADD_FACT,
    Worker,
    default_worker,
    enqueue_fact,
    enqueue_procedural,
)

DIM = 4
FACT_MARKER = "原子事实抽取器"
ENTITY_MARKER = "实体抽取器"
PROC_MARKER = "程序性记忆抽取器"


class FakeEmbeddings:
    dim = DIM

    def embed(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class RoutedLLM:
    def __init__(self, *, facts=None, fail=False):
        self.facts = {"facts": ["用户对花生过敏"]} if facts is None else facts
        self.fail = fail
        self.calls: list[str] = []

    def complete_json(self, *, system: str, user: str, timeout_ms: int):
        if FACT_MARKER in system:
            self.calls.append("fact")
            if self.fail:
                raise LLMUnavailableError("side down")
            return self.facts
        if ENTITY_MARKER in system:
            self.calls.append("entity")
            return {"entities": []}
        if PROC_MARKER in system:
            self.calls.append("procedural")
            return {
                "description": "列出目录",
                "task_type": "inspection",
                "steps": [{"action": "列出目录", "command": "ls"}],
                "tags": ["cli"],
            }
        raise AssertionError(f"未知提示词：{system[:30]}")


def make_config(tmp_path, **overrides) -> Config:
    base = dict(
        db_path=str(tmp_path / "ams.sqlite3"),
        embedding_dim=DIM,
        side_llm_endpoint="http://side.local/v1",
        side_llm_model="side",
        agents_home=str(tmp_path / ".agents"),
    )
    base.update(overrides)
    return Config(**base)


@pytest.fixture()
def config(tmp_path) -> Config:
    return make_config(tmp_path)


@pytest.fixture()
def db(config):
    database = Database(config).open()
    yield database
    database.close()


SCOPE = Scope(tenant_id="t1", user_id="u1")


# ------------------------------------------------------------------ 队列原语

def test_enqueue_claim_complete_deletes_row(db):
    queue = TaskQueue(db)
    task_id = queue.enqueue(TASK_ADD_FACT, {"messages": []})
    assert queue.pending_count() == 1

    claimed = queue.claim(limit=1)
    assert [task.id for task in claimed] == [task_id]
    assert claimed[0].attempts == 1
    assert queue.depth() == {"running": 1}

    queue.complete(task_id)
    assert db.scalar("SELECT count(*) FROM task_queue") == 0


def test_claim_respects_run_after(db):
    queue = TaskQueue(db)
    queue.enqueue(TASK_ADD_FACT, {}, run_after="2999-01-01T00:00:00Z")
    assert queue.claim() == []


def test_fail_schedules_retry_and_reports_exhaustion(db):
    queue = TaskQueue(db, max_attempts=2)
    task_id = queue.enqueue(TASK_ADD_FACT, {})
    queue.claim()

    assert queue.fail(task_id, "boom") is True
    row = db.query_one("SELECT status, last_error, run_after FROM task_queue WHERE id = ?", (task_id,))
    assert row["status"] == "queued" and row["last_error"] == "boom" and row["run_after"]

    db.write("UPDATE task_queue SET run_after = NULL WHERE id = ?", (task_id,))
    queue.claim()
    assert queue.fail(task_id, "boom again") is False  # attempts 已达上限
    purged = queue.purge_exhausted()
    assert [task.id for task in purged] == [task_id]
    assert db.scalar("SELECT count(*) FROM task_queue") == 0


def test_replay_repairs_interrupted_tasks(db):
    queue = TaskQueue(db)
    queue.enqueue(TASK_ADD_FACT, {})
    queue.claim()

    assert queue.replay() == 1
    assert queue.depth() == {"queued": 1}
    assert [task.attempts for task in queue.claim()] == [2]  # 重放不重置 attempts


# ------------------------------------------------------------------ Worker

def test_worker_deletes_task_on_success(db):
    queue = TaskQueue(db)
    seen: list[dict] = []
    worker = Worker(queue, {"demo": seen.append})
    queue.enqueue("demo", {"n": 1})

    outcomes = worker.run_once()

    assert outcomes[0].ok is True
    assert seen == [{"n": 1}]
    assert db.scalar("SELECT count(*) FROM task_queue") == 0


def test_worker_schedules_retry_on_failure(db):
    queue = TaskQueue(db)

    def boom(payload):
        raise LLMUnavailableError("side down")

    worker = Worker(queue, {"demo": boom})
    queue.enqueue("demo", {})

    outcomes = worker.run_once()

    assert outcomes[0].ok is False
    assert outcomes[0].retry_scheduled is True
    assert "llm_unavailable" in (outcomes[0].error or "")
    assert queue.depth() == {"queued": 1}


def test_worker_drops_unknown_task_type(db):
    queue = TaskQueue(db)
    queue.enqueue("nope", {})
    outcomes = Worker(queue, {}).run_once()
    assert outcomes[0].error == "unknown_task_type"
    assert db.scalar("SELECT count(*) FROM task_queue") == 0


def test_drain_stops_when_batch_all_fails(db):
    queue = TaskQueue(db)

    def boom(payload):
        raise RuntimeError("nope")

    worker = Worker(queue, {"demo": boom})
    for _ in range(3):
        queue.enqueue("demo", {})

    outcomes = worker.drain()
    # 一轮全失败即停：三条都被领取并退避重排，不会在同一个退避周期里反复空转
    assert len(outcomes) == 3
    assert all(outcome.retry_scheduled for outcome in outcomes)
    assert queue.depth() == {"queued": 3}


# ------------------------------------------------------------------ 异步写入管道

def test_async_add_fact_runs_end_to_end(db, config):
    llm = RoutedLLM()
    worker = default_worker(db, config, llm, FakeEmbeddings())
    queue = TaskQueue(db)

    enqueue_fact(queue, [{"role": "user", "content": "我花生过敏"}], SCOPE)
    outcomes = worker.drain()

    assert [outcome.ok for outcome in outcomes] == [True]
    assert db.scalar("SELECT count(*) FROM memories") == 1
    assert db.scalar("SELECT data FROM memories") == "用户对花生过敏"
    assert db.scalar("SELECT count(*) FROM task_queue") == 0


def test_async_add_fact_returns_task_on_llm_failure(db, config):
    worker = default_worker(db, config, RoutedLLM(fail=True), FakeEmbeddings())
    queue = TaskQueue(db)

    enqueue_fact(queue, "我花生过敏", SCOPE)
    outcomes = worker.run_once()

    assert outcomes[0].retry_scheduled is True
    assert db.scalar("SELECT count(*) FROM memories") == 0
    assert queue.pending_count() == 1  # 任务没丢，等下个退避周期


def test_async_add_procedural_registers_counts(db, config):
    llm = RoutedLLM()
    worker = default_worker(db, config, llm, FakeEmbeddings())
    queue = TaskQueue(db)

    enqueue_procedural(queue, [{"name": "run_command", "arguments": {"cmd": "ls"}}], SCOPE)
    outcomes = worker.drain()

    assert [outcome.ok for outcome in outcomes] == [True]
    assert queue.pending_count() == 0
    assert db.scalar("SELECT count(*) FROM memories WHERE memory_type = 'procedural_memory'") == 1
    assert db.scalar("SELECT task_type FROM memories WHERE memory_type = 'procedural_memory'") == "inspection"


def test_scope_roundtrip_through_payload(db, config):
    queue = TaskQueue(db)
    enqueue_fact(queue, "我花生过敏", Scope(tenant_id="t1", user_id="u1", project_id="proj_a"))
    task = queue.claim()[0]
    restored = Scope.from_dict(task.payload["scope"])
    assert restored.tenant_id == "t1" and restored.project_id == "proj_a"


def test_scope_from_dict_rejects_missing_tenant():
    from ams.errors import InvalidScopeError

    with pytest.raises(InvalidScopeError):
        Scope.from_dict({"user_id": "u1"})
