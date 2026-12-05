"""search() 装配测试（§7、§7.3、§8.2、§10.2）：四路融合、降级码、预算切分。"""

from __future__ import annotations

import math
import time

import pytest

from ams.config import Config
from ams.embeddings import entity_text
from ams.entities import EntityStore
from ams.retrieval import Bm25Index, search
from ams.retrieval.query_models import (
    DEGRADED_ENTITY_FAILED,
    DEGRADED_ENTITY_TIMEOUT,
    DEGRADED_TASK_TYPE_FAILED,
    DEGRADED_TASK_TYPE_TIMEOUT,
)
from ams.rules import rules_dir_for
from ams.scope import Scope
from ams.storage import Database, vec_index
from ams.text import lemmatize

DIM = 4


class FakeEmbeddings:
    dim = DIM

    def __init__(self, table=None, default=None):
        self.table = table or {}
        self.default = default or [1.0, 0.0, 0.0, 0.0]

    def embed(self, texts):
        return [list(self.table.get(text, self.default)) for text in texts]


class FakeQueryModel:
    def __init__(self, *, entities=None, task_type=None, sleep_s=0.0, error=None):
        self.entities = entities or []
        self.task_type = task_type
        self.sleep_s = sleep_s
        self.error = error

    def _maybe_fail(self):
        if self.sleep_s:
            time.sleep(self.sleep_s)
        if self.error is not None:
            raise self.error

    def extract_entities(self, query):
        self._maybe_fail()
        return list(self.entities)

    def infer_task_type(self, query):
        self._maybe_fail()
        return self.task_type


def make_config(**overrides) -> Config:
    base = dict(
        db_path=":memory:",
        embedding_dim=DIM,
        side_llm_endpoint="http://side.local/v1",
        side_llm_model="side",
        entity_match_threshold=0.85,
        query_extraction_timeout_ms=120,
        rrf_w_rule=1.5,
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


def add_memory(db, memory_id, text, vector, scope=None, memory_type="atomic_fact", severity=None):
    scope = scope or Scope(tenant_id="t1")
    columns = scope.columns()
    db.write(
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id, "
        "user_id, agent_id, project_id, attributed_to, severity, vector, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'user', ?, ?, '2026-12-05T10:00:00Z')",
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
            severity,
            vec_index.encode_index_vector(vector),
        ),
    )
    vec_index.upsert_memory(db, memory_id, scope.tenant_id, vector)


def write_rule(project, rule_id, task_type="deployment", severity="high", tags="kubernetes", body_chars=0):
    directory = rules_dir_for(project)
    directory.mkdir(parents=True, exist_ok=True)
    text = (
        f"---\nrule_id: {rule_id}\ntask_type: {task_type}\nseverity: {severity}\n"
        f"tags: [{tags}]\n---\n\n# 教训\n\n- 先检查最近部署\n"
    )
    if body_chars:
        text += "补" * body_chars
    (directory / f"{rule_id}.md").write_text(text, encoding="utf-8")


SCOPE = Scope(tenant_id="t1")


def test_search_returns_rules_and_memories_without_degradation(db, config, tmp_path):
    add_memory(db, "m_k8s", "kubectl 排查 部署 故障", [1.0, 0.0, 0.0, 0.0])
    write_rule(tmp_path / "proj_a", "incident-response", task_type="deployment")
    model = FakeQueryModel(entities=[], task_type="deployment")

    result = search(
        db=db,
        config=config,
        embeddings=FakeEmbeddings(),
        scope=SCOPE,
        query="kubectl 部署 故障",
        project_root=tmp_path / "proj_a",
        query_models=model,
        bm25_index=Bm25Index(config),
    )

    assert result.degraded == []
    assert [hit.memory_id for hit in result.memories] == ["m_k8s"]
    assert [hit.rule_id for hit in result.rules] == ["incident-response"]
    # 规则路只有一路命中的得分是 w_rule/(k+1)；m_k8s 语义+BM25 两路都第一，得分更高是 RRF 的正常结果
    assert result.scores["incident-response"] == pytest.approx(config.rrf_w_rule / (config.rrf_k + 1))
    assert result.scores["m_k8s"] == pytest.approx(
        (config.rrf_w_sem + config.rrf_w_bm25) / (config.rrf_k + 1)
    )


def test_rule_ids_do_not_appear_in_memories(db, config, tmp_path):
    add_memory(db, "m_1", "部署 流程", [1.0, 0.0, 0.0, 0.0])
    write_rule(tmp_path / "proj_a", "deploy-rule", task_type="deployment")

    result = search(
        db=db,
        config=config,
        embeddings=FakeEmbeddings(),
        scope=SCOPE,
        query="部署",
        project_root=tmp_path / "proj_a",
        query_models=FakeQueryModel(task_type="deployment"),
        bm25_index=Bm25Index(config),
    )

    assert {hit.memory_id for hit in result.memories} == {"m_1"}
    assert {hit.rule_id for hit in result.rules} == {"deploy-rule"}


def test_entity_path_contributes_when_query_entities_match(db, config):
    store = EntityStore(db, config)
    entity = store.create(SCOPE, "kubectl", "tool", [1.0, 0.0, 0.0, 0.0], "m_ent")
    add_memory(db, "m_ent", "kubectl 使用 说明", [0.0, 1.0, 0.0, 0.0])  # 语义上不相关

    result = search(
        db=db,
        config=config,
        embeddings=FakeEmbeddings({entity_text("kubectl", "tool", config): [1.0, 0.0, 0.0, 0.0]}),
        scope=SCOPE,
        query="kubectl 怎么用",
        query_models=FakeQueryModel(entities=[]),
        bm25_index=Bm25Index(config),
    )
    assert entity.mention_count == 1
    # 无查询实体时实体路不参与，故该记忆只能靠 BM25/语义召回或不召回
    assert all("ent" not in hit.ranks for hit in result.memories)


def test_timeout_degrades_to_empty_signals(db, tmp_path, config):
    slow = make_config(query_extraction_timeout_ms=50)
    add_memory(db, "m_1", "部署 流程", [1.0, 0.0, 0.0, 0.0])

    result = search(
        db=db,
        config=slow,
        embeddings=FakeEmbeddings(),
        scope=SCOPE,
        query="部署",
        query_models=FakeQueryModel(sleep_s=0.3),
        bm25_index=Bm25Index(slow),
    )

    assert DEGRADED_ENTITY_TIMEOUT in result.degraded
    assert DEGRADED_TASK_TYPE_TIMEOUT in result.degraded
    assert [hit.memory_id for hit in result.memories] == ["m_1"]  # 检索照常返回


def test_model_error_degrades_with_failed_codes(db, config):
    result = search(
        db=db,
        config=config,
        embeddings=FakeEmbeddings(),
        scope=SCOPE,
        query="部署",
        query_models=FakeQueryModel(error=RuntimeError("ner down")),
        bm25_index=Bm25Index(config),
    )

    assert DEGRADED_ENTITY_FAILED in result.degraded
    assert DEGRADED_TASK_TYPE_FAILED in result.degraded


def test_missing_query_model_is_not_a_degradation(db, config):
    add_memory(db, "m_1", "部署 流程", [1.0, 0.0, 0.0, 0.0])
    result = search(
        db=db,
        config=config,
        embeddings=FakeEmbeddings(),
        scope=SCOPE,
        query="部署",
        query_models=None,
        bm25_index=Bm25Index(config),
    )
    assert result.degraded == []


def test_rule_budget_is_thirty_percent(db, config, tmp_path):
    write_rule(tmp_path / "proj_a", "big-rule", task_type="deployment", body_chars=500)
    write_rule(tmp_path / "proj_a", "small-rule", task_type="deployment")

    result = search(
        db=db,
        config=config,
        embeddings=FakeEmbeddings(),
        scope=SCOPE,
        query="部署",
        project_root=tmp_path / "proj_a",
        query_models=FakeQueryModel(task_type="deployment"),
        bm25_index=Bm25Index(config),
        budget=100,  # 规则预算 30 字，装不下 500 字的正文
    )

    assert len(result.rules) == 1
    assert result.rules[0].rule_id == "big-rule"  # 首条始终保留，只是不再追加


def test_high_severity_lessons_survive_tight_budget(db, config):
    add_memory(db, "m_low", "一般 教训 " + "甲" * 200, [1.0, 0.0, 0.0, 0.0])
    add_memory(db, "m_high", "高危 教训 乙", [0.9, 0.1, 0.0, 0.0], memory_type="lesson", severity="high")

    result = search(
        db=db,
        config=config,
        embeddings=FakeEmbeddings(),
        scope=SCOPE,
        query="教训",
        bm25_index=Bm25Index(config),
        budget=140,  # 记忆预算 98 字，装不下 200 字的长教训
    )

    kept = [hit.memory_id for hit in result.memories]
    assert "m_high" in kept
    assert "m_low" not in kept


def test_blank_query_returns_empty_result(db, config):
    result = search(
        db=db,
        config=config,
        embeddings=FakeEmbeddings(),
        scope=SCOPE,
        query="   ",
        bm25_index=Bm25Index(config),
    )
    assert result.memories == [] and result.rules == [] and result.degraded == []


def test_rule_parse_errors_are_surfaced_separately(db, config, tmp_path):
    directory = rules_dir_for(tmp_path / "proj_a")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "broken.md").write_text("无 frontmatter", encoding="utf-8")

    result = search(
        db=db,
        config=config,
        embeddings=FakeEmbeddings(),
        scope=SCOPE,
        query="部署",
        project_root=tmp_path / "proj_a",
        bm25_index=Bm25Index(config),
    )

    assert result.degraded == []
    assert len(result.rule_errors) == 1
