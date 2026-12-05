"""BM25 路测试（§7.1、B2）：作用域内统计、排序、增量与失效重建。"""

from __future__ import annotations

import pytest

from ams.config import Config
from ams.retrieval import bm25
from ams.scope import Scope
from ams.storage import Database, vec_index
from ams.text import lemmatize

DIM = 4


def make_config(**overrides) -> Config:
    base = dict(
        db_path=":memory:",
        embedding_dim=DIM,
        side_llm_endpoint="http://side.local/v1",
        side_llm_model="side",
    )
    base.update(overrides)
    return Config(**base)


@pytest.fixture()
def config() -> Config:
    return make_config()


@pytest.fixture()
def db(tmp_path, config):
    database = Database(config.with_overrides(db_path=str(tmp_path / "ams.sqlite3"))).open()
    yield database
    database.close()


def add_memory(db, memory_id, text, scope=None, memory_type="atomic_fact"):
    scope = scope or Scope(tenant_id="t1")
    columns = scope.columns()
    db.write(
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, "
        "tenant_id, user_id, agent_id, project_id, attributed_to, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'user', ?)",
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
            f"2026-12-05T10:00:{memory_id[-2:]:>2}Z" if memory_id[-2:].isdigit() else "2026-12-05T10:00:00Z",
        ),
    )


def test_bm25_ranks_term_frequency_and_rare_terms(db, config):
    add_memory(db, "m_00", "kubectl 排查 部署 故障")
    add_memory(db, "m_01", "部署 流程 说明")
    add_memory(db, "m_02", "无关 内容")

    index = bm25.Bm25Index(config).ensure_fresh(db)
    path = index.search(db, Scope(tenant_id="t1"), bm25.tokens_of("kubectl 部署"))

    assert path.ids[0] == "m_00"  # 命中两个词且含稀有词
    assert "m_02" not in path.ids


def test_bm25_ignores_other_tenants_in_statistics(db, config):
    add_memory(db, "m_00", "部署 失败", Scope(tenant_id="t1"))
    add_memory(db, "m_01", "部署 失败", Scope(tenant_id="t2"))

    index = bm25.Bm25Index(config).ensure_fresh(db)
    t1 = index.search(db, Scope(tenant_id="t1"), bm25.tokens_of("部署"))
    t2 = index.search(db, Scope(tenant_id="t2"), bm25.tokens_of("部署"))

    assert t1.ids == ("m_00",)
    assert t2.ids == ("m_01",)


def test_bm25_respects_project_scope(db, config):
    add_memory(db, "m_00", "部署 流程", Scope(tenant_id="t1", project_id="proj_a"))
    add_memory(db, "m_01", "部署 流程", Scope(tenant_id="t1", project_id="proj_b"))

    index = bm25.Bm25Index(config).ensure_fresh(db)
    path = index.search(db, Scope(tenant_id="t1", project_id="proj_a"), bm25.tokens_of("部署"))

    assert path.ids == ("m_00",)


def test_bm25_excludes_non_retrievable_types(db, config):
    add_memory(db, "m_00", "部署 流程")
    add_memory(db, "m_01", "部署 流程", memory_type="procedural_memory")

    index = bm25.Bm25Index(config).ensure_fresh(db)
    path = index.search(db, Scope(tenant_id="t1"), bm25.tokens_of("部署"))

    assert path.ids == ("m_00",)


def test_bm25_rebuilds_when_documents_change(db, config):
    add_memory(db, "m_00", "部署 流程")
    index = bm25.Bm25Index(config).ensure_fresh(db)
    assert index.search(db, Scope(tenant_id="t1"), bm25.tokens_of("回滚")).ids == ()

    add_memory(db, "m_01", "回滚 步骤")
    path = index.search(db, Scope(tenant_id="t1"), bm25.tokens_of("回滚"))

    assert path.ids == ("m_01",)


def test_bm25_incremental_add_and_remove(db, config):
    index = bm25.Bm25Index(config).ensure_fresh(db)
    index.add("m_09", lemmatize("灰度 发布 策略"), Scope(tenant_id="t1"))
    assert index.search(db, Scope(tenant_id="t1"), bm25.tokens_of("灰度"), top_n=5).ids == ("m_09",)

    index.remove("m_09")
    assert index.search(db, Scope(tenant_id="t1"), bm25.tokens_of("灰度"), top_n=5).ids == ()


def test_bm25_empty_query_and_limit(db, config):
    add_memory(db, "m_00", "部署 流程")
    index = bm25.Bm25Index(config).ensure_fresh(db)

    assert index.search(db, Scope(tenant_id="t1"), []).ids == ()
    assert index.search(db, Scope(tenant_id="t1"), bm25.tokens_of("部署"), top_n=0).ids == ()


def test_bm25_snapshot_tracks_new_rows(db, config):
    add_memory(db, "m_00", "部署 流程")
    index = bm25.Bm25Index(config)
    index.ensure_fresh(db)
    first = index._snapshot
    add_memory(db, "m_01", "部署 流程")
    index.ensure_fresh(db)

    assert index._snapshot != first
    assert vec_index.index_available(db) is True  # 索引扩展可用，但不影响 BM25 口径
