"""遗忘四形态与链接迁移原子性（增量改造指令 §2.2、§2.5、P2 验收）。

核心不变量：
- 过期 / 取代**不触碰**实体链接，只在检索层过滤（过滤侧在 P3 验证）；
- 软删除**必须迁移**链接（有效 → 已遗忘），恢复要迁回，硬删除两个列表都清空；
- 链接迁移与引用计数在同一次数据库操作内完成，重复调用幂等；
- 用户手动写入的记忆不被自动取代；
- 作用域归属在后端校验，跨作用域操作报权限错误。
"""

from __future__ import annotations

import json
import threading

import pytest

from ams.clock import add_days_iso
from ams.config import Config
from ams.entities.store import EntityStore
from ams.errors import InvalidScopeError, SchemaValidationError
from ams.memories.store import (
    BATCH_STATUS_APPLIED,
    BATCH_STATUS_PREVIEW,
    EXPIRY_STATUS_CLEARED,
    EXPIRY_STATUS_SET,
    FORGET_STATUS_ALREADY_FORGOTTEN,
    FORGET_STATUS_FORGOTTEN,
    FORGET_STATUS_NOT_FOUND,
    PURGE_STATUS_DELETED,
    RESTORE_STATUS_NOT_FORGOTTEN,
    RESTORE_STATUS_NOT_FOUND,
    RESTORE_STATUS_RESTORED,
    SUPERSEDE_STATUS_ALREADY,
    SUPERSEDE_STATUS_MANUAL_PROTECTED,
    SUPERSEDE_STATUS_SUPERSEDED,
    MemoryStore,
)
from ams.scope import Scope
from ams.service import Ams
from ams.storage import vec_index
from ams.storage.db import Database
from ams.storage.vectors import encode
from ams.text.tokenize import lemmatize

DIM = 4
SCOPE = Scope(tenant_id="t1")
OTHER_SCOPE = Scope(tenant_id="t1", project_id="proj_other")
CREATED = "2026-12-05T10:00:00Z"
VECTOR = [1.0, 0.0, 0.0, 0.0]


@pytest.fixture()
def config(tmp_path) -> Config:
    return Config(
        db_path=str(tmp_path / "ams.sqlite3"),
        embedding_dim=DIM,
        side_llm_endpoint="http://side.local/v1",
        side_llm_model="side",
    )


@pytest.fixture()
def db(config: Config) -> Database:
    database = Database(config).open()
    yield database
    database.close()


@pytest.fixture()
def store(db: Database, config: Config) -> MemoryStore:
    return MemoryStore(db, config)


def add_memory(
    db: Database,
    memory_id: str,
    *,
    scope: Scope = SCOPE,
    memory_type: str = "atomic_fact",
    source: str = "auto",
    text: str | None = None,
) -> str:
    text = text or f"记忆内容 {memory_id}"
    columns = scope.columns()
    db.write(
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id, "
        "user_id, agent_id, project_id, attributed_to, source, vector, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'agent', ?, ?, ?)",
        (
            memory_id,
            memory_type,
            text,
            f"hash_{memory_id}",
            lemmatize(text),
            columns["tenant_id"],
            columns["user_id"],
            columns["agent_id"],
            columns["project_id"],
            source,
            encode(VECTOR),
            CREATED,
        ),
    )
    vec_index.upsert_memory(db, memory_id, columns["tenant_id"], VECTOR)
    return memory_id


def link(db: Database, config: Config, name: str, memory_ids: list[str]) -> str:
    """建一个实体并链接首批记忆，返回实体 ID。"""
    store = EntityStore(db, config)
    entity = store.create(SCOPE, name, "tool", VECTOR, memory_ids[0])
    for memory_id in memory_ids[1:]:
        store.append_link(entity.id, memory_id)
    return entity.id


# ---------------------------------------------------------------- 软删除


def test_soft_delete_migrates_links(db, config, store):
    memory = add_memory(db, "m1")
    add_memory(db, "m2")
    entity_id = link(db, config, "kubectl", ["m1", "m2"])

    outcome = store.soft_delete(memory, SCOPE)

    assert outcome.status == FORGET_STATUS_FORGOTTEN
    assert outcome.links_moved == 1
    assert outcome.forget_reason == "user"
    entity = EntityStore(db, config).get(entity_id)
    assert entity.linked_memory_ids == ("m2",)
    assert entity.forgotten_memory_ids == ("m1",)
    assert entity.mention_count == 1
    assert store.get(memory).forgotten is True


def test_soft_delete_is_idempotent(db, config, store):
    memory = add_memory(db, "m1")
    add_memory(db, "m2")
    entity_id = link(db, config, "kubectl", ["m1", "m2"])
    store.soft_delete(memory, SCOPE)

    again = store.soft_delete(memory, SCOPE)

    assert again.status == FORGET_STATUS_ALREADY_FORGOTTEN
    assert again.links_moved == 0
    entity = EntityStore(db, config).get(entity_id)
    assert entity.forgotten_memory_ids == ("m1",)  # 没有重复迁移
    assert entity.mention_count == 1  # 没有重复递减


def test_soft_delete_last_link_leaves_valid_empty_array(db, config, store):
    memory = add_memory(db, "m1")
    entity_id = link(db, config, "solo", ["m1"])

    store.soft_delete(memory, SCOPE)

    entity = EntityStore(db, config).get(entity_id)
    assert entity.linked_memory_ids == ()
    assert entity.forgotten_memory_ids == ("m1",)
    assert entity.mention_count == 0
    # 空数组必须是合法 JSON，否则 CHECK(json_valid) 会炸
    row = db.query_one("SELECT linked_memory_ids FROM entities WHERE id = ?", (entity_id,))
    assert json.loads(row["linked_memory_ids"]) == []


def test_soft_delete_migrates_every_linked_entity(db, config, store):
    memory = add_memory(db, "m1")
    first = link(db, config, "kubectl", ["m1"])
    second = link(db, config, "helm", ["m1"])

    outcome = store.soft_delete(memory, SCOPE)

    assert outcome.links_moved == 2
    store_entities = EntityStore(db, config)
    for entity_id in (first, second):
        assert store_entities.get(entity_id).forgotten_memory_ids == ("m1",)


def test_privacy_forget_skips_retention(db, store):
    memory = add_memory(db, "m1")

    outcome = store.soft_delete(memory, SCOPE, reason="privacy", now=CREATED)

    assert outcome.retention_until == CREATED  # 保留期为零：下次清理直接物理删除
    assert store.get(memory).retention_until == CREATED


def test_regular_forget_uses_configured_retention(db, store, config):
    memory = add_memory(db, "m1")

    outcome = store.soft_delete(memory, SCOPE, now=CREATED)

    assert outcome.retention_until == add_days_iso(CREATED, config.soft_delete_retention_days)


def test_soft_delete_unknown_memory(db, store):
    assert store.soft_delete("nope", SCOPE).status == FORGET_STATUS_NOT_FOUND


# ---------------------------------------------------------------- 恢复


def test_restore_moves_links_back(db, config, store):
    memory = add_memory(db, "m1")
    add_memory(db, "m2")
    entity_id = link(db, config, "kubectl", ["m1", "m2"])
    store.soft_delete(memory, SCOPE)

    outcome = store.restore(memory, SCOPE)

    assert outcome.status == RESTORE_STATUS_RESTORED
    assert outcome.links_restored == 1
    entity = EntityStore(db, config).get(entity_id)
    assert entity.linked_memory_ids == ("m2", "m1")
    assert entity.forgotten_memory_ids == ()
    assert entity.mention_count == 2
    assert store.get(memory).forgotten is False


def test_restore_is_idempotent(db, config, store):
    memory = add_memory(db, "m1")
    entity_id = link(db, config, "kubectl", ["m1"])
    store.soft_delete(memory, SCOPE)
    store.restore(memory, SCOPE)

    again = store.restore(memory, SCOPE)

    assert again.status == RESTORE_STATUS_NOT_FORGOTTEN
    entity = EntityStore(db, config).get(entity_id)
    assert entity.mention_count == 1  # 没有重复加回


def test_restore_after_purge_returns_not_found(db, store):
    memory = add_memory(db, "m1")
    store.soft_delete(memory, SCOPE)
    store.hard_delete(memory, SCOPE, confirm=True)

    assert store.restore(memory, SCOPE).status == RESTORE_STATUS_NOT_FOUND


# ---------------------------------------------------------------- 硬删除


def test_hard_delete_requires_confirm(db, config, store):
    memory = add_memory(db, "m1")
    entity_id = link(db, config, "kubectl", ["m1"])

    with pytest.raises(SchemaValidationError):
        store.hard_delete(memory, SCOPE)

    assert store.get(memory) is not None  # 什么都没删
    assert EntityStore(db, config).get(entity_id).linked_memory_ids == ("m1",)


def test_hard_delete_clears_both_link_lists(db, config, store):
    memory = add_memory(db, "m1")
    add_memory(db, "m2")
    entity_id = link(db, config, "kubectl", ["m1", "m2"])
    store.soft_delete(memory, SCOPE)  # 先软删：m1 落到已遗忘列表

    outcome = store.hard_delete(memory, SCOPE, confirm=True)

    assert outcome.status == PURGE_STATUS_DELETED
    assert outcome.links_purged == 1
    assert store.get(memory) is None
    entity = EntityStore(db, config).get(entity_id)
    assert entity.linked_memory_ids == ("m2",)
    assert entity.forgotten_memory_ids == ()  # 不留悬空引用
    assert entity.mention_count == 1  # 已遗忘的链接不重复递减


def test_hard_delete_active_memory_decrements_count(db, config, store):
    memory = add_memory(db, "m1")
    add_memory(db, "m2")
    entity_id = link(db, config, "kubectl", ["m1", "m2"])

    store.hard_delete(memory, SCOPE, confirm=True)

    entity = EntityStore(db, config).get(entity_id)
    assert entity.linked_memory_ids == ("m2",)
    assert entity.mention_count == 1


def test_hard_delete_is_the_only_physical_delete_path(config, db, store):
    """没有第二条能绕过 confirm 的物理删除入口（曾有过历史接口，已删除）。"""
    assert not hasattr(store, "delete")
    assert not hasattr(Ams, "delete_memory")


# ---------------------------------------------------------------- 过期


def test_set_expiry_does_not_touch_links(db, config, store):
    memory = add_memory(db, "m1")
    entity_id = link(db, config, "kubectl", ["m1"])
    entities = EntityStore(db, config)
    before = entities.get(entity_id)

    outcome = store.set_expiry(memory, SCOPE, "2026-12-31T00:00:00Z")

    assert outcome.status == EXPIRY_STATUS_SET
    after = entities.get(entity_id)
    assert after.linked_memory_ids == before.linked_memory_ids
    assert after.forgotten_memory_ids == ()
    assert after.mention_count == before.mention_count
    record = store.get(memory)
    assert record.expires_at == "2026-12-31T00:00:00Z"
    assert record.is_expired("2027-01-01T00:00:00Z") is True
    assert record.is_expired("2026-12-30T00:00:00Z") is False


def test_clear_expiry(db, store):
    memory = add_memory(db, "m1")
    store.set_expiry(memory, SCOPE, "2026-12-31T00:00:00Z")

    outcome = store.set_expiry(memory, SCOPE, None)

    assert outcome.status == EXPIRY_STATUS_CLEARED
    assert store.get(memory).expires_at is None


def test_invalid_expiry_rejected(db, store):
    memory = add_memory(db, "m1")
    with pytest.raises(SchemaValidationError):
        store.set_expiry(memory, SCOPE, "2026/12/31")


# ---------------------------------------------------------------- 取代


def test_supersede_does_not_touch_links(db, config, store):
    old = add_memory(db, "m_old")
    new = add_memory(db, "m_new")
    entity_id = link(db, config, "kubectl", ["m_old"])
    entities = EntityStore(db, config)
    before = entities.get(entity_id)

    outcome = store.supersede(old, SCOPE, by_memory_id=new)

    assert outcome.status == SUPERSEDE_STATUS_SUPERSEDED
    after = entities.get(entity_id)
    assert after.linked_memory_ids == before.linked_memory_ids
    assert after.forgotten_memory_ids == ()
    record = store.get(old)
    assert record.superseded is True and record.superseded_by == "m_new"


def test_supersede_protects_manual_memories(db, store):
    manual = add_memory(db, "m_manual", source="manual")
    auto = add_memory(db, "m_auto")

    refused = store.supersede(manual, SCOPE, by_memory_id=auto)
    assert refused.status == SUPERSEDE_STATUS_MANUAL_PROTECTED
    assert store.get(manual).superseded is False

    allowed = store.supersede(manual, SCOPE, by_memory_id=auto, allow_manual=True)
    assert allowed.status == SUPERSEDE_STATUS_SUPERSEDED


def test_supersede_is_idempotent(db, store):
    old = add_memory(db, "m_old")
    new = add_memory(db, "m_new")
    store.supersede(old, SCOPE, by_memory_id=new)

    again = store.supersede(old, SCOPE, by_memory_id=new)

    assert again.status == SUPERSEDE_STATUS_ALREADY


def test_supersede_rejects_cycle(db, store):
    first = add_memory(db, "m_a")
    second = add_memory(db, "m_b")
    store.supersede(first, SCOPE, by_memory_id=second)

    with pytest.raises(SchemaValidationError):
        store.supersede(second, SCOPE, by_memory_id=first)


def test_supersede_rejects_self_and_unknown_successor(db, store):
    memory = add_memory(db, "m_a")
    with pytest.raises(SchemaValidationError):
        store.supersede(memory, SCOPE, by_memory_id=memory)
    assert (
        store.supersede(memory, SCOPE, by_memory_id="nope").status
        == "successor_not_found"
    )


# ---------------------------------------------------------------- 作用域归属


def test_cross_scope_forget_is_rejected(db, store):
    memory = add_memory(db, "m1", scope=OTHER_SCOPE)

    with pytest.raises(InvalidScopeError):
        store.soft_delete(memory, SCOPE)

    assert store.get(memory).forgotten is False


def test_cross_scope_purge_is_rejected(db, store):
    memory = add_memory(db, "m1", scope=OTHER_SCOPE)

    with pytest.raises(InvalidScopeError):
        store.hard_delete(memory, SCOPE, confirm=True)

    assert store.get(memory) is not None


# ---------------------------------------------------------------- 批量


def test_batch_forget_previews_before_applying(config, db, store):
    small = store  # 阈值调到 2，5 条记忆必然先预览
    store.config = config.with_overrides(forget_batch_preview_threshold=2)
    for index in range(5):
        add_memory(db, f"m{index}")

    preview = store.batch_forget(SCOPE)

    assert preview.status == BATCH_STATUS_PREVIEW
    assert preview.affected == 5
    assert preview.executed is False
    assert all(store.get(f"m{i}").forgotten is False for i in range(5))

    applied = store.batch_forget(SCOPE, confirm=True)

    assert applied.status == BATCH_STATUS_APPLIED
    assert applied.affected == 5
    assert all(store.get(f"m{i}").forgotten is True for i in range(5))
    assert small is store


def test_batch_hard_delete_needs_confirm(db, store):
    for index in range(3):
        add_memory(db, f"m{index}")

    preview = store.batch_forget(SCOPE, hard=True)

    assert preview.status == BATCH_STATUS_PREVIEW and preview.hard is True
    assert store.get("m0") is not None

    applied = store.batch_forget(SCOPE, hard=True, confirm=True)

    assert applied.status == BATCH_STATUS_APPLIED and applied.affected == 3
    assert store.get("m0") is None


def test_batch_forget_is_scope_filtered(db, store):
    add_memory(db, "m_mine")
    add_memory(db, "m_theirs", scope=OTHER_SCOPE)

    outcome = store.batch_forget(SCOPE, confirm=True)

    assert outcome.affected == 1
    assert store.get("m_mine").forgotten is True
    assert store.get("m_theirs").forgotten is False


def test_batch_forget_skips_already_forgotten(db, store):
    add_memory(db, "m1")
    store.soft_delete("m1", SCOPE)

    outcome = store.batch_forget(SCOPE, confirm=True)

    assert outcome.affected == 0


# ---------------------------------------------------------------- 并发


def test_concurrent_append_and_forget_keep_lists_consistent(db, config, store):
    """链接迁移与追加并发时不能互相覆盖：单语句原子 + 串行化写入共同保证。"""
    entity_id = link(db, config, "kubectl", [f"m{i}" for i in range(4)])
    entities = EntityStore(db, config)
    for index in range(4, 8):
        add_memory(db, f"m{index}")

    errors: list[BaseException] = []

    def forget(index: int) -> None:
        try:
            entities.forget_link(entity_id, f"m{index}")
        except BaseException as exc:  # pragma: no cover - 只在失败时记录
            errors.append(exc)

    def append(index: int) -> None:
        try:
            entities.append_link(entity_id, f"m{index}")
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=forget, args=(index,)) for index in range(4)]
    threads += [threading.Thread(target=append, args=(index,)) for index in range(4, 8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    entity = entities.get(entity_id)
    assert set(entity.linked_memory_ids) == {f"m{i}" for i in range(4, 8)}
    assert set(entity.forgotten_memory_ids) == {f"m{i}" for i in range(4)}
    assert entity.mention_count == 4
    assert not set(entity.linked_memory_ids) & set(entity.forgotten_memory_ids)


def test_forget_link_twice_does_not_double_count(db, config, store):
    entity_id = link(db, config, "kubectl", ["m1", "m2"])
    entities = EntityStore(db, config)

    assert entities.forget_link(entity_id, "m1") == "moved"
    assert entities.forget_link(entity_id, "m1") == "already_forgotten"

    entity = entities.get(entity_id)
    assert entity.mention_count == 1
    assert entity.forgotten_memory_ids == ("m1",)


def test_forget_link_of_unlinked_memory_is_noop(db, config, store):
    entity_id = link(db, config, "kubectl", ["m1"])
    entities = EntityStore(db, config)

    assert entities.forget_link(entity_id, "m_absent") == "absent"
    assert entities.get(entity_id).mention_count == 1


# ---------------------------------------------------------------- 门面接口（§2.5 六个操作）


class _NoopEmbeddings:
    """遗忘操作不调用嵌入模型；被调用即说明路径越界。"""

    dim = DIM

    def embed(self, texts):  # pragma: no cover
        raise AssertionError("遗忘接口不应调用嵌入模型")


class _NoopLLM:
    def complete_json(self, *, system, user, timeout_ms):  # pragma: no cover
        raise AssertionError("遗忘接口不应调用旁路 LLM")


@pytest.fixture()
def ams(config):
    service = Ams(config, _NoopLLM(), _NoopEmbeddings())
    yield service
    service.close()


def test_facade_exposes_six_forgetting_operations(ams, db):
    for name in (
        "forget_memory",
        "purge_memory",
        "forget_scope",
        "supersede_memory",
        "restore_memory",
        "set_memory_expiry",
    ):
        assert callable(getattr(ams, name))


def test_facade_forget_then_restore_roundtrip(ams, db):
    add_memory(db, "m1")

    forgotten = ams.forget_memory("m1", SCOPE, reason="llm")
    assert forgotten.status == FORGET_STATUS_FORGOTTEN
    assert ams.get_memory("m1").forgotten is True

    restored = ams.restore_memory("m1", SCOPE)
    assert restored.status == RESTORE_STATUS_RESTORED
    assert ams.get_memory("m1").forgotten is False

    purged = ams.purge_memory("m1", SCOPE, confirm=True)
    assert purged.status == PURGE_STATUS_DELETED
    assert ams.get_memory("m1") is None


def test_facade_purge_requires_confirm(ams, db):
    add_memory(db, "m1")
    with pytest.raises(SchemaValidationError):
        ams.purge_memory("m1", SCOPE)
    assert ams.get_memory("m1") is not None


def test_facade_batch_forget_preview_then_confirm(ams, db):
    for index in range(3):
        add_memory(db, f"m{index}")

    preview = ams.forget_scope(SCOPE, hard=True)
    assert preview.status == BATCH_STATUS_PREVIEW
    assert ams.get_memory("m0") is not None

    applied = ams.forget_scope(SCOPE, hard=True, confirm=True)
    assert applied.status == BATCH_STATUS_APPLIED
    assert ams.get_memory("m0") is None


def test_facade_supersede_and_expiry(ams, db):
    add_memory(db, "m_old")
    add_memory(db, "m_new")

    superseded = ams.supersede_memory("m_old", SCOPE, by_memory_id="m_new")
    assert superseded.status == SUPERSEDE_STATUS_SUPERSEDED
    assert ams.get_memory("m_old").superseded_by == "m_new"

    expiry = ams.set_memory_expiry("m_new", SCOPE, "2027-01-01T00:00:00Z")
    assert expiry.status == EXPIRY_STATUS_SET
    assert ams.get_memory("m_new").is_expired("2027-02-01T00:00:00Z") is True
