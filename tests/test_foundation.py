"""骨架层测试：配置、作用域、分词、数据库迁移与并发写入契约。

覆盖 ADR-0001 的 I1/I2/I4 与说明书 §4.5.6、§5.3、§11 #1。
"""

from __future__ import annotations

import sqlite3

import pytest

from ams.config import Config, from_mapping, load
from ams.errors import InvalidScopeError, SchemaValidationError, StorageUnavailableError
from ams.scope import Scope
from ams.storage import Database, cosine, decode, encode
from ams.text import keywords, lemmatize


def make_config(**overrides) -> Config:
    base = dict(
        db_path=":memory:",
        embedding_dim=8,
        side_llm_endpoint="http://side-llm.local/v1",
        side_llm_model="side-model",
    )
    base.update(overrides)
    return Config(**base)


# ------------------------------------------------------------------ 配置

def test_config_requires_side_llm_endpoint():
    with pytest.raises(SchemaValidationError) as excinfo:
        Config(db_path=":memory:")
    assert "side_llm_endpoint" in str(excinfo.value)


def test_config_rejects_unknown_key():
    with pytest.raises(SchemaValidationError):
        from_mapping({"top_n_semanticc": 10})


def test_config_allows_reusing_session_llm_endpoint():
    """宿主可以显式选择会话模型做旁路抽取（DSH 插件默认如此）。"""
    config = make_config(
        side_llm_endpoint="http://main.local/v1",
        session_llm_endpoint="http://main.local/v1",
    )
    assert config.side_llm_endpoint == "http://main.local/v1"


def test_config_env_override_casts_types():
    config = load(
        env={
            "AMS_SIDE_LLM_ENDPOINT": "http://side/v1",
            "AMS_TOP_N_SEMANTIC": "17",
            "AMS_RRF_W_ENT": "0.5",
            "AMS_RRF_OVERLAP_SOFT_CAP_ENABLED": "false",
        }
    )
    assert config.top_n_semantic == 17
    assert config.rrf_w_ent == 0.5
    assert config.rrf_overlap_soft_cap_enabled is False


def test_config_rejects_budget_mismatch():
    with pytest.raises(SchemaValidationError):
        make_config(budget_rule_ratio=0.5, budget_memory_ratio=0.6)


# ------------------------------------------------------------------ 作用域

def test_scope_requires_tenant():
    with pytest.raises(InvalidScopeError):
        Scope(tenant_id="  ")


def test_scope_columns_encode_global_as_empty_string():
    columns = Scope(tenant_id="t1", user_id="u1").columns()
    assert columns == {"tenant_id": "t1", "user_id": "u1", "agent_id": "", "project_id": ""}
    assert Scope(tenant_id="t1").is_global is True


def test_entity_filter_gates_tenant_and_user_levels():
    scope = Scope(tenant_id="t1", user_id="u1")
    assert scope.entity_filter("tenant") == ("tenant_id = ?", ["t1"])
    assert scope.entity_filter("user") == ("tenant_id = ? AND user_scope = ?", ["t1", "u1"])
    assert scope.entity_user_scope("tenant") == ""
    assert scope.entity_user_scope("user") == "u1"


def test_entity_filter_user_level_requires_user_id():
    with pytest.raises(InvalidScopeError):
        Scope(tenant_id="t1").entity_filter("user")


# ------------------------------------------------------------------ 分词

def test_lemmatize_drops_stopwords_and_punctuation():
    text = lemmatize("排查生产故障时，应先检查最近的部署变更。")
    assert "的" not in text.split()
    assert "部署" in text and "故障" in text


def test_keywords_keep_content_words_only():
    words = keywords("排查生产故障时应先检查最近的部署变更")
    assert "部署" in words
    assert all(word not in {"的", "时"} for word in words)


# ------------------------------------------------------------------ 向量

def test_vector_roundtrip_and_cosine():
    vector = [0.1, -0.2, 0.3]
    assert decode(encode(vector)) == pytest.approx(vector)
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0


# ------------------------------------------------------------------ 数据库

@pytest.fixture()
def db(tmp_path):
    config = make_config(db_path=str(tmp_path / "ams.sqlite3"))
    database = Database(config).open()
    yield database
    database.close()


def test_migrations_are_idempotent(db):
    db.migrate()  # 二次迁移不得报错
    tables = {row["name"] for row in db.query("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}
    assert {"memories", "entities", "task_queue", "approvals", "skills", "schema_meta"} <= tables


def test_vec_index_created_when_extension_available(db):
    if not db.vec_enabled:
        pytest.skip("sqlite-vec 不可用，走 BLOB 降级路径")
    assert db.scalar("SELECT value FROM schema_meta WHERE key = 'vec_dim'") == "8"


def _insert_entity(db: Database, entity_id: str = "ent_01") -> None:
    db.write(
        "INSERT INTO entities (id, canonical_name, entity_type, tenant_id, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (entity_id, "kubectl", "tool", "t1", "2026-12-05T10:00:00Z", "2026-12-05T10:00:00Z"),
    )


def test_linked_memory_append_is_atomic_single_statement(db):
    """§11 #1：不许先读后写。单条 UPDATE 同时追加链接并自增计数。"""
    _insert_entity(db)
    db.write(
        "UPDATE entities SET linked_memory_ids = json_insert(linked_memory_ids, '$[#]', ?), "
        "mention_count = mention_count + 1, updated_at = ? WHERE id = ?",
        ("mem_01", "2026-12-05T10:01:00Z", "ent_01"),
    )
    db.write(
        "UPDATE entities SET linked_memory_ids = json_insert(linked_memory_ids, '$[#]', ?), "
        "mention_count = mention_count + 1, updated_at = ? WHERE id = ?",
        ("mem_02", "2026-12-05T10:02:00Z", "ent_01"),
    )
    row = db.query_one("SELECT linked_memory_ids, mention_count FROM entities WHERE id = 'ent_01'")
    assert row["linked_memory_ids"] == '["mem_01","mem_02"]'
    assert row["mention_count"] == 2


def test_entity_name_unique_within_scope(db):
    """I4：同 scope 内同名实体重复创建应被唯一索引拦住。"""
    _insert_entity(db, "ent_01")
    with pytest.raises(SchemaValidationError):
        _insert_entity(db, "ent_02")


def test_pending_approval_unique_per_skill(db):
    """§5.3：审批期间同 name 草稿复用，不产生第二个 approval_id。"""
    db.write(
        "INSERT INTO approvals (approval_id, skill_name, scope_level, draft_path, created_at, expires_at, updated_at) "
        "VALUES (?, ?, 'global', ?, ?, ?, ?)",
        ("apr_01", "deploy-k8s-app", "~/.agents/skills/.pending/deploy-k8s-app/SKILL.md",
         "2026-12-05T10:20:00Z", "2026-12-12T10:20:00Z", "2026-12-05T10:20:00Z"),
    )
    with pytest.raises(SchemaValidationError):
        db.write(
            "INSERT INTO approvals (approval_id, skill_name, scope_level, draft_path, created_at, expires_at, updated_at) "
            "VALUES (?, ?, 'global', ?, ?, ?, ?)",
            ("apr_02", "deploy-k8s-app", "~/.agents/skills/.pending/deploy-k8s-app/SKILL.md",
             "2026-12-05T10:21:00Z", "2026-12-12T10:21:00Z", "2026-12-05T10:21:00Z"),
        )


def test_task_queue_survives_and_is_deletable(db):
    """A2：待办表承载异步写入，完成即物理删除。"""
    db.write(
        "INSERT INTO task_queue (task_type, payload, created_at) VALUES (?, ?, ?)",
        ("add_fact", '{"messages": []}', "2026-12-05T10:00:00Z"),
    )
    assert db.scalar("SELECT count(*) FROM task_queue WHERE status = 'queued'") == 1
    db.write("DELETE FROM task_queue WHERE task_type = ?", ("add_fact",))
    assert db.scalar("SELECT count(*) FROM task_queue") == 0


def test_write_rejects_invalid_enum(db):
    with pytest.raises(SchemaValidationError):
        db.write(
            "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id, attributed_to, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("mem_x", "guess", "text", "hash", "text", "t1", "user", "2026-12-05T10:00:00Z"),
        )


def test_memories_dedupe_by_scope_and_hash(db):
    sql = (
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id, attributed_to, created_at) "
        "VALUES (?, 'atomic_fact', ?, ?, ?, ?, 'user', ?)"
    )
    params = ("mem_01", "用户对花生过敏", "hash1", "用户 花生 过敏", "t1", "2026-12-05T10:00:00Z")
    db.write(sql, params)
    with pytest.raises(SchemaValidationError):
        db.write(sql, ("mem_02", "用户对花生过敏", "hash1", "用户 花生 过敏", "t1", "2026-12-05T10:01:00Z"))


def test_storage_unavailable_does_not_leak_sqlite_errors(db):
    with pytest.raises(SchemaValidationError):
        db.write("INSERT INTO memories (id) VALUES ('x')")
    assert not issubclass(SchemaValidationError, sqlite3.Error)
    assert issubclass(StorageUnavailableError, Exception)
