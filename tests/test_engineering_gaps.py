"""补齐的三个工程缺口测试：启动恢复（§11 #12）、容量淘汰（§4.5.4/B4）、废弃约定（§11 #15）。"""

from __future__ import annotations

import json

import pytest

from ams.config import Config
from ams.entities import EntityStore
from ams.maintenance import Scheduler
from ams.scope import Scope
from ams.service import Ams
from ams.skills import SkillDraft
from ams.skills.pending import ApprovalStore
from ams.storage import Database

DIM = 4


class FakeEmbeddings:
    dim = DIM

    def embed(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class FakeLLM:
    def complete_json(self, *, system: str, user: str, timeout_ms: int):
        return {"facts": [], "entities": []}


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


SCOPE = Scope(tenant_id="t1")


# ------------------------------------------------------------------ §11 #12 启动恢复

def test_pending_approvals_survive_restart(db, config):
    store = ApprovalStore(config, db)
    store.create(
        SkillDraft(name="deploy-k8s-app", description="d", steps=("a",), scope_level="global"),
        trigger_reason="hit_count=3",
    )
    # 模拟"上一进程只写了文件、DB 索引丢了"
    db.write("DELETE FROM approvals")

    # 新进程启动 → Ams 构造时从 .pending/ 重建索引
    service = Ams(config, FakeLLM(), FakeEmbeddings())
    try:
        row = service.db.query_one("SELECT approval_id, status FROM approvals")
        assert row is not None and row["status"] == "pending"
        assert len(service.list_pending_approvals()) == 1
    finally:
        service.close()


def test_sync_from_files_is_idempotent(db, config):
    store = ApprovalStore(config, db)
    store.create(
        SkillDraft(name="x", description="d", steps=("a",), scope_level="global"),
        trigger_reason="r",
    )
    assert store.sync_from_files() == 1
    assert store.sync_from_files() == 1
    assert db.scalar("SELECT count(*) FROM approvals") == 1


# ------------------------------------------------------------------ §4.5.4 容量淘汰

def add_memory(db, memory_id, created_at="2026-12-05T10:00:00Z"):
    db.write(
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id, "
        "attributed_to, created_at) VALUES (?, 'atomic_fact', 'x', ?, 'x', 't1', 'user', ?)",
        (memory_id, f"hash_{memory_id}", created_at),
    )


def test_eviction_keeps_newest_and_marks_truncated(db, config):
    store = EntityStore(db, config)
    entity = store.create(SCOPE, "kubectl", "tool", [1.0, 0.0, 0.0, 0.0], "mem_0")
    for index in range(1, 5):
        add_memory(db, f"mem_{index}", f"2026-12-0{index + 1}T10:00:00Z")
        store.append_link(entity.id, f"mem_{index}")
    db.write("UPDATE entities SET truncated_pending = 1 WHERE id = ?", (entity.id,))

    removed = store.evict_overflow(entity.id, cap=2)

    assert removed == 3  # 6 条里留最新 2 条
    refreshed = store.get(entity.id)
    assert len(refreshed.linked_memory_ids) == 2
    assert set(refreshed.linked_memory_ids) == {"mem_3", "mem_4"}
    assert refreshed.mention_count == 2
    assert refreshed.truncated is True
    assert refreshed.truncated_pending is False


def test_eviction_clears_pending_marker_when_under_cap(db, config):
    store = EntityStore(db, config)
    entity = store.create(SCOPE, "kubectl", "tool", [1.0, 0.0, 0.0, 0.0], "mem_0")
    db.write("UPDATE entities SET truncated_pending = 1 WHERE id = ?", (entity.id,))

    assert store.evict_overflow(entity.id, cap=10) == 0
    assert store.get(entity.id).truncated_pending is False


def test_eviction_drops_links_to_deleted_memories_first(db, config):
    store = EntityStore(db, config)
    entity = store.create(SCOPE, "kubectl", "tool", [1.0, 0.0, 0.0, 0.0], "mem_alive")
    add_memory(db, "mem_alive", "2026-12-01T10:00:00Z")
    store.append_link(entity.id, "mem_gone")

    assert store.evict_overflow(entity.id, cap=1) == 1
    assert store.get(entity.id).linked_memory_ids == ("mem_alive",)


def test_scheduler_runs_eviction(db, config):
    # 建链时用默认（大）上限，写入路径不会拦；再用小上限的配置去淘汰
    store = EntityStore(db, config)
    entity = store.create(SCOPE, "kubectl", "tool", [1.0, 0.0, 0.0, 0.0], "mem_0")
    add_memory(db, "mem_0", "2026-12-01T10:00:00Z")
    for index in range(1, 4):
        add_memory(db, f"mem_{index}", f"2026-12-0{index + 1}T10:00:00Z")
        store.append_link(entity.id, f"mem_{index}")
    db.write("UPDATE entities SET truncated_pending = 1 WHERE id = ?", (entity.id,))

    capped = config.with_overrides(entity_linked_memory_cap=2)
    summary = Scheduler(db, capped).run_all()

    assert summary.evicted_links == 2  # 4 条链留最新 2 条
    assert store.get(entity.id).truncated is True

# ------------------------------------------------------------------ §6.7 文件锁

def test_file_lock_serializes_holders(tmp_path):
    """第二个持有者在第一个释放前拿不到锁（§6.7 串行化）。"""
    import threading
    import time

    from ams.locking import LockTimeout, skill_lock

    directory = tmp_path / "skill"
    entered = threading.Event()
    release = threading.Event()

    def holder() -> None:
        with skill_lock(directory):
            entered.set()
            release.wait(timeout=5)

    thread = threading.Thread(target=holder)
    thread.start()
    assert entered.wait(timeout=5)

    import pytest as _pytest

    with _pytest.raises(LockTimeout):
        with skill_lock(directory, timeout_s=0.1):
            pass

    release.set()
    thread.join(timeout=5)
    started = time.monotonic()
    with skill_lock(directory, timeout_s=5):
        pass
    assert time.monotonic() - started < 2
    assert not (directory / ".lock").exists()


def test_stale_lock_is_reclaimed(tmp_path):
    import os
    import time

    from ams.locking import skill_lock

    directory = tmp_path / "skill"
    directory.mkdir()
    lock = directory / ".lock"
    lock.write_text("99999", encoding="utf-8")
    old = time.time() - 120
    os.utime(lock, (old, old))

    with skill_lock(directory, timeout_s=1, stale_after_s=60):
        pass
    assert not lock.exists()
