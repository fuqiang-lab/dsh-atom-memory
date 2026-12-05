"""遗忘功能 P1：数据模型扩展、迁移与回滚（增量改造指令 §4.2、§4.3）。

验收信号（P1）：
- 老数据可读：迁移前的行（没有新列）在迁移后仍能被读成 ``MemoryRecord``；
- 迁移可回滚：迁移 → 回滚 → 系统正常打开 → 数据完整 → 再迁移；
- 回归基线一致：不调用任何遗忘接口时，四路检索结果与改造前的黄金快照逐条相同。
"""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import pytest

import baseline_retrieval as baseline
from ams.clock import utc_now_iso
from ams.config import Config
from ams.errors import SchemaValidationError
from ams.memories.store import MemoryStore
from ams.scope import Scope
from ams.storage.db import Database

LATEST_VERSION = 3
DIM = baseline.DIM
GOLDEN = json.loads(baseline.GOLDEN_PATH.read_text(encoding="utf-8"))


def _init_script() -> str:
    return (
        resources.files("ams.storage")
        .joinpath("migrations")
        .joinpath("001_init.sql")
        .read_text(encoding="utf-8")
    )


class _PinnedDatabase(Database):
    """冻结在迁移前 schema 的 Database：用来构造"迁移前的生产库"。"""

    def migrate(self) -> None:
        if self.schema_version() == 0:
            self.conn.executescript(_init_script())
            self.conn.execute("PRAGMA user_version = 1")


@pytest.fixture()
def config(tmp_path: Path) -> Config:
    return baseline.make_config(db_path=str(tmp_path / "ams.sqlite3"))


@pytest.fixture()
def db(config: Config) -> Database:
    database = Database(config).open()
    yield database
    database.close()


def _columns(db: Database, table: str) -> set[str]:
    return {row["name"] for row in db.query(f"PRAGMA table_info({table})")}


FORGETTING_COLUMNS = {
    "expires_at",
    "superseded_by",
    "superseded_at",
    "forgotten_at",
    "forget_reason",
    "retention_until",
    "source",
    "last_accessed_at",
    "access_count",
}


# ---------------------------------------------------------------- 回归基线


def test_retrieval_matches_pre_migration_golden_snapshot(db, config, tmp_path):
    """不调用任何遗忘接口时，四路检索结果与改造前逐条一致（§4.2 第 1、2 项）。"""
    snapshot = baseline.build_and_snapshot(db, config, tmp_path / "proj_a")
    assert snapshot == GOLDEN


# ---------------------------------------------------------------- 迁移


def test_migration_advances_to_latest_version(db):
    assert db.schema_version() == LATEST_VERSION
    assert FORGETTING_COLUMNS <= _columns(db, "memories")
    assert "forgotten_memory_ids" in _columns(db, "entities")


def test_migration_is_idempotent(config):
    first = Database(config).open()
    try:
        first.migrate()
        assert first.schema_version() == LATEST_VERSION
    finally:
        first.close()

    second = Database(config).open()
    try:
        second.migrate()
        assert second.schema_version() == LATEST_VERSION
    finally:
        second.close()


def test_pre_migration_rows_are_readable_after_migration(config, tmp_path):
    """迁移前的数据快照：老行没有新列，迁移后按默认值补齐且检索结果不变。"""
    path = config.db_path
    old = _PinnedDatabase(config).open()
    try:
        assert old.schema_version() == 1
        assert not FORGETTING_COLUMNS & _columns(old, "memories")
        baseline.build_scenario(old, config, tmp_path / "proj_a")
    finally:
        old.close()

    upgraded = Database(config).open()
    try:
        assert upgraded.schema_version() == LATEST_VERSION
        row = upgraded.query_one("SELECT * FROM memories WHERE id = 'm_k8s'")
        assert row["source"] == "auto"
        assert row["access_count"] == 0
        assert row["forgotten_at"] is None and row["retention_until"] is None
        assert row["expires_at"] is None and row["superseded_by"] is None

        record = MemoryStore(upgraded, config).get("m_k8s")
        assert record is not None
        assert record.source == "auto" and not record.forgotten and not record.superseded
        assert record.is_expired() is False and record.access_count == 0

        entity = upgraded.query_one("SELECT * FROM entities LIMIT 1")
        assert json.loads(entity["forgotten_memory_ids"]) == []

        migrated = baseline.snapshot(upgraded, config, tmp_path / "proj_a")
    finally:
        upgraded.close()

    assert migrated == GOLDEN
    assert Path(path).exists()


# ---------------------------------------------------------------- 回滚


def test_rollback_removes_new_columns_and_keeps_data(db, config, tmp_path):
    baseline.build_scenario(db, config, tmp_path / "proj_a")
    before = db.scalar("SELECT count(*) FROM memories")

    assert db.rollback(1) == 1
    assert db.schema_version() == 1
    assert not FORGETTING_COLUMNS & _columns(db, "memories")
    assert "forgotten_memory_ids" not in _columns(db, "entities")
    assert db.scalar("SELECT count(*) FROM memories") == before

    # 回滚后旧列齐全，记录照常可读（新字段回落默认值）
    record = MemoryStore(db, config).get("m_k8s")
    assert record is not None
    assert record.data and record.source == "auto" and not record.forgotten

    db.migrate()
    assert db.schema_version() == LATEST_VERSION
    assert FORGETTING_COLUMNS <= _columns(db, "memories")


def test_rollback_refuses_when_down_script_is_missing(db):
    with pytest.raises(SchemaValidationError):
        db.rollback(0)  # 001 没有 down 脚本
    # 拒绝必须是原子的：不能停在"回滚了一半"的版本上
    assert db.schema_version() == LATEST_VERSION
    assert FORGETTING_COLUMNS <= _columns(db, "memories")


def test_rollback_target_out_of_range_rejected(db):
    with pytest.raises(SchemaValidationError):
        db.rollback(LATEST_VERSION + 1)


# ---------------------------------------------------------------- 新列写入


def test_insert_fact_records_manual_source(db, config):
    store = MemoryStore(db, config)
    memory_id = store.insert_fact(
        scope=Scope(tenant_id="t1"),
        text="用户 要求 记住 花生 过敏",
        text_lemmatized="用户 要求 记住 花生 过敏",
        data_hash="hash_manual",
        vector=[1.0, 0.0, 0.0, 0.0],
        attributed_to="user",
        source="manual",
    )
    assert memory_id is not None
    record = store.get(memory_id)
    assert record is not None and record.source == "manual"


def test_insert_fact_defaults_to_auto_source(db, config):
    store = MemoryStore(db, config)
    memory_id = store.insert_fact(
        scope=Scope(tenant_id="t1"),
        text="部署 需要 两 副本",
        text_lemmatized="部署 需要 两 副本",
        data_hash="hash_auto",
        vector=[1.0, 0.0, 0.0, 0.0],
        attributed_to="agent",
    )
    assert memory_id is not None
    record = store.get(memory_id)
    assert record is not None and record.source == "auto"


def test_unknown_source_is_rejected(db, config):
    store = MemoryStore(db, config)
    with pytest.raises(SchemaValidationError):
        store.insert_fact(
            scope=Scope(tenant_id="t1"),
            text="随便",
            text_lemmatized="随便",
            data_hash="hash_bad",
            vector=[1.0, 0.0, 0.0, 0.0],
            attributed_to="user",
            source="user_typed",
        )


def test_forget_reason_enum_is_enforced_by_schema(db):
    db.write(
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id,"
        " attributed_to, created_at) VALUES ('m_x','atomic_fact','x','h','x','t1','user',?)",
        (utc_now_iso(),),
    )
    db.write("UPDATE memories SET forgotten_at = ? WHERE id = 'm_x'", (utc_now_iso(),))
    with pytest.raises(SchemaValidationError):
        db.write("UPDATE memories SET forget_reason = 'boredom' WHERE id = 'm_x'")


# ---------------------------------------------------------------- 配置


def test_decay_is_disabled_by_default_and_gentle(config):
    assert config.decay_enabled is False
    assert 0.0 < config.decay_scale_min <= config.decay_scale_max <= 1.0
    assert config.decay_scale_min > 0.5  # 默认值下最冷记忆不会被压到接近零
    assert 0.0 <= config.decay_weight <= 1.0
    assert config.decay_half_life_days > 0
    assert config.soft_delete_retention_days >= 0
    assert config.orphan_entity_retention_days >= 2 * config.soft_delete_retention_days


@pytest.mark.parametrize(
    "overrides",
    [
        {"decay_half_life_days": 0},
        {"decay_access_saturation": 0},
        {"decay_weight": 1.5},
        {"decay_scale_min": 0.9, "decay_scale_max": 0.5},
        {"decay_scale_min": 0.0},
        {"soft_delete_retention_days": 100, "orphan_entity_retention_days": 150},
        {"forget_batch_preview_threshold": 0},
        {"access_record_queue_cap": 0},
        {"task_drain_interval_s": 0},
    ],
)
def test_invalid_forgetting_config_is_rejected(config, overrides):
    with pytest.raises(SchemaValidationError):
        config.with_overrides(**overrides)


def test_forgetting_config_defaults_are_pinned(config):
    """默认值即文档：这些数字变了，README 的配置表就得跟着改。"""
    assert config.decay_enabled is False
    assert config.decay_half_life_days == 30.0
    assert config.decay_access_saturation == 5.0
    assert config.decay_weight == 0.35
    assert config.decay_scale_min == 0.6
    assert config.decay_scale_max == 1.0
    assert config.soft_delete_retention_days == 30
    assert config.orphan_entity_retention_days == 180
    assert config.forget_batch_preview_threshold == 50
    assert config.access_record_queue_cap == 1000
    assert config.task_drain_interval_s == 5.0


def test_unknown_config_key_still_rejected(config):
    with pytest.raises(SchemaValidationError):
        config.with_overrides(decay_half_life_day=30)  # 拼错必须报错，不能静默忽略
