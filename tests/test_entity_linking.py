"""实体链接测试：§4.5.1 排除清单、§4.5.2 前缀、§4.5.3 多候选命中与阈值、§4.5.4 生命周期。

用可控的假嵌入与假旁路 LLM，不依赖网络。
"""

from __future__ import annotations

import math

import pytest

from ams.config import Config
from ams.embeddings import entity_text, memory_text
from ams.entities import (
    ENTITY_TYPES,
    EntityLinker,
    EntityStore,
    extract_entities,
    parse_entities,
)
from ams.errors import (
    InvalidScopeError,
    LLMUnavailableError,
    SchemaValidationError,
)
from ams.scope import Scope
from ams.storage import Database
from ams.text import lemmatize

DIM = 4


class FakeEmbeddings:
    """按预设表返回向量；未登记文本返回 ``default``。"""

    dim = DIM

    def __init__(self, table: dict[str, list[float]], default: list[float] | None = None) -> None:
        self.table = table
        self.default = default or [1.0, 0.0, 0.0, 0.0]
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return [list(self.table.get(text, self.default)) for text in texts]


class FakeSideLLM:
    def __init__(self, payload=None, *, error: Exception | None = None) -> None:
        self.payload = {"entities": []} if payload is None else payload
        self.error = error
        self.calls: list[dict] = []

    def complete_json(self, *, system: str, user: str, timeout_ms: int):
        self.calls.append({"system": system, "user": user, "timeout_ms": timeout_ms})
        if self.error is not None:
            raise self.error
        return self.payload


def make_config(**overrides) -> Config:
    base = dict(
        db_path=":memory:",
        embedding_dim=DIM,
        side_llm_endpoint="http://side.local/v1",
        side_llm_model="side",
        entity_match_threshold=0.85,
        entity_match_top_k=3,
    )
    base.update(overrides)
    return Config(**base)


@pytest.fixture()
def db(tmp_path):
    config = make_config(db_path=str(tmp_path / "ams.sqlite3"))
    database = Database(config).open()
    yield database
    database.close()


def insert_memory(db: Database, memory_id: str = "mem_01", scope: Scope | None = None, text: str = "用户对花生过敏") -> str:
    scope = scope or Scope(tenant_id="t1")
    db.write(
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, "
        "tenant_id, user_id, agent_id, project_id, attributed_to, created_at) "
        "VALUES (?, 'atomic_fact', ?, ?, ?, ?, ?, ?, ?, 'user', '2026-12-05T10:00:00Z')",
        (
            memory_id,
            text,
            f"hash_{memory_id}",
            lemmatize(text),
            scope.tenant_id,
            scope.user_id or "",
            scope.agent_id or "",
            scope.project_id or "",
        ),
    )
    return memory_id


def unit(cos: float) -> list[float]:
    """构造一个与基准向量 [1,0,0,0] 余弦正好为 cos 的单位向量。"""
    return [cos, math.sqrt(max(0.0, 1.0 - cos * cos)), 0.0, 0.0]


def build_linker(db, side_llm, embeddings, config) -> EntityLinker:
    return EntityLinker(db, config, side_llm, embeddings)


# ------------------------------------------------------------------ §4.5.2 前缀

def test_memory_and_entity_prefixes_follow_scheme():
    plain = make_config(embedding_prefix_scheme="none")
    assert memory_text("花生", plain) == "花生"
    assert entity_text("kubectl", "tool", plain) == "tool: kubectl"

    typed = make_config(embedding_prefix_scheme="typed")
    assert memory_text("花生", typed) == "fact: 花生"
    assert entity_text("kubectl", "tool", typed) == "entity: tool: kubectl"

    bare = make_config(entity_vector_includes_type=False)
    assert entity_text("kubectl", "tool", bare) == "kubectl"


# ------------------------------------------------------------------ §4.5.1 抽取闸门

def test_parse_entities_filters_generic_terms_and_punctuation():
    mentions = parse_entities(
        {
            "entities": [
                {"name": "kubectl", "type": "tool"},
                {"name": "用户", "type": "person"},
                {"name": "系统", "type": "product"},
                {"name": "Agent", "type": "other"},
                {"name": "42", "type": "other"},
                {"name": "。", "type": "other"},
                {"name": "Kubectl", "type": "tool"},
            ]
        }
    )
    assert [mention.canonical_name for mention in mentions] == ["kubectl"]


def test_parse_entities_coerces_unknown_type_instead_of_dropping():
    mentions = parse_entities([{"name": "Apollo", "type": "spaceship"}])
    assert mentions[0].entity_type == "other"
    assert set(ENTITY_TYPES) >= {"other"}


def test_parse_entities_accepts_bare_strings_and_explicit_fields():
    mentions = parse_entities([{"canonical_name": "张伟", "entity_type": "person"}, "GraphConf 2025"])
    assert [(m.canonical_name, m.entity_type) for m in mentions] == [
        ("张伟", "person"),
        ("GraphConf 2025", "other"),
    ]


def test_extract_entities_rejects_non_json_payload():
    class BadLLM:
        def complete_json(self, **kwargs):
            return "not json"

    with pytest.raises(SchemaValidationError):
        extract_entities(BadLLM(), "文本", make_config())


def test_extract_entities_skips_llm_call_for_blank_text():
    llm = FakeSideLLM()
    assert extract_entities(llm, "   ", make_config()) == []
    assert llm.calls == []


# ------------------------------------------------------------------ §4.5.3 匹配

def test_new_entity_created_when_no_candidate_reaches_threshold(db):
    insert_memory(db)
    config = make_config()
    embeddings = FakeEmbeddings({entity_text("kubectl", "tool", config): unit(0.5)})
    linker = build_linker(db, FakeSideLLM({"entities": [{"name": "kubectl", "type": "tool"}]}), embeddings, config)

    result = linker.link("mem_01", "用 kubectl 排查故障", Scope(tenant_id="t1"))

    assert result.status == "linked"
    assert len(result.created_entity_ids) == 1
    store = EntityStore(db, config)
    stored = store.get(result.created_entity_ids[0])
    assert stored is not None
    assert stored.linked_memory_ids == ("mem_01",)
    assert stored.mention_count == 1
    assert db.scalar("SELECT entity_link_status FROM memories WHERE id = 'mem_01'") == "linked"


def test_similarity_exactly_at_threshold_counts_as_hit(db):
    """§12.1：相似度恰好等于阈值时视为命中。"""
    config = make_config()
    store = EntityStore(db, config)
    existing = store.create(Scope(tenant_id="t1"), "kubectl", "tool", [1.0, 0.0, 0.0, 0.0], "mem_00")

    insert_memory(db)
    embeddings = FakeEmbeddings({entity_text("kubectl", "tool", config): unit(0.85)})
    linker = build_linker(db, FakeSideLLM({"entities": [{"name": "kubectl", "type": "tool"}]}), embeddings, config)

    result = linker.link("mem_01", "kubectl 相关", Scope(tenant_id="t1"))

    assert result.created_entity_ids == []
    assert result.entity_ids == [existing.id]
    refreshed = store.get(existing.id)
    assert refreshed is not None
    assert refreshed.linked_memory_ids == ("mem_00", "mem_01")
    assert refreshed.mention_count == 2


def test_all_candidates_above_threshold_are_linked(db):
    """§4.5.3：多个候选均超阈值时全部命中，而非只取 top-1。"""
    config = make_config(entity_match_top_k=5)
    store = EntityStore(db, config)
    k8s = store.create(Scope(tenant_id="t1"), "K8s", "tool", unit(0.99), "mem_00")
    kubernetes = store.create(Scope(tenant_id="t1"), "Kubernetes", "tool", unit(0.97), "mem_00")

    insert_memory(db)
    embeddings = FakeEmbeddings({entity_text("K8s", "tool", config): [1.0, 0.0, 0.0, 0.0]})
    linker = build_linker(db, FakeSideLLM({"entities": [{"name": "K8s", "type": "tool"}]}), embeddings, config)

    result = linker.link("mem_01", "K8s 部署", Scope(tenant_id="t1"))

    assert set(result.entity_ids) == {k8s.id, kubernetes.id}
    assert store.get(k8s.id).linked_memory_ids == ("mem_00", "mem_01")
    assert store.get(kubernetes.id).linked_memory_ids == ("mem_00", "mem_01")


def test_duplicate_link_is_not_counted_twice(db):
    config = make_config()
    store = EntityStore(db, config)
    entity = store.create(Scope(tenant_id="t1"), "kubectl", "tool", [1.0, 0.0, 0.0, 0.0], "mem_01")

    assert store.append_link(entity.id, "mem_01") == "duplicate"
    refreshed = store.get(entity.id)
    assert refreshed.linked_memory_ids == ("mem_01",)
    assert refreshed.mention_count == 1


def test_capacity_cap_marks_truncated_pending_without_dropping(db):
    """组 B 裁决 B4：写入路径只打标记，淘汰异步执行。"""
    config = make_config(entity_linked_memory_cap=2)
    store = EntityStore(db, config)
    entity = store.create(Scope(tenant_id="t1"), "kubectl", "tool", [1.0, 0.0, 0.0, 0.0], "mem_01")
    assert store.append_link(entity.id, "mem_02") == "appended"
    assert store.append_link(entity.id, "mem_03") == "capacity"

    refreshed = store.get(entity.id)
    assert refreshed.linked_memory_ids == ("mem_01", "mem_02")
    assert refreshed.truncated_pending is True
    assert refreshed.truncated is False  # 淘汰尚未执行


def test_llm_failure_degrades_to_skipped_without_blocking(db):
    insert_memory(db)
    config = make_config()
    linker = build_linker(
        db,
        FakeSideLLM(error=LLMUnavailableError("side llm timeout")),
        FakeEmbeddings({}),
        config,
    )

    result = linker.link("mem_01", "文本", Scope(tenant_id="t1"))

    assert result.status == "skipped"
    assert "entity_extraction_failed" in (result.reason or "")
    assert db.scalar("SELECT entity_link_status FROM memories WHERE id = 'mem_01'") == "skipped"


def test_malformed_llm_output_degrades_to_skipped(db):
    insert_memory(db)

    class BadLLM:
        def complete_json(self, **kwargs):
            return {"entities": "不是数组"}

    result = build_linker(db, BadLLM(), FakeEmbeddings({}), make_config()).link(
        "mem_01", "文本", Scope(tenant_id="t1")
    )
    assert result.status == "skipped"


def test_linking_unknown_memory_raises(db):
    with pytest.raises(SchemaValidationError):
        build_linker(db, FakeSideLLM(), FakeEmbeddings({}), make_config()).link(
            "mem_missing", "文本", Scope(tenant_id="t1")
        )


# ------------------------------------------------------------------ §4.5.6 scope

def test_candidates_are_scoped_by_tenant(db):
    config = make_config()
    store = EntityStore(db, config)
    store.create(Scope(tenant_id="t2"), "kubectl", "tool", [1.0, 0.0, 0.0, 0.0], "mem_x")

    assert store.candidates(Scope(tenant_id="t1"), [1.0, 0.0, 0.0, 0.0]) == []
    assert len(store.candidates(Scope(tenant_id="t2"), [1.0, 0.0, 0.0, 0.0])) == 1


def test_user_level_scope_isolates_entities(db):
    config = make_config(entity_scope_level="user")
    store = EntityStore(db, config)
    mine = store.create(Scope(tenant_id="t1", user_id="u1"), "kubectl", "tool", [1.0, 0.0, 0.0, 0.0], "mem_01")

    assert [c.entity.id for c in store.candidates(Scope(tenant_id="t1", user_id="u2"), [1.0, 0.0, 0.0, 0.0])] == []
    assert [c.entity.id for c in store.candidates(Scope(tenant_id="t1", user_id="u1"), [1.0, 0.0, 0.0, 0.0])] == [mine.id]
    with pytest.raises(InvalidScopeError):
        store.candidates(Scope(tenant_id="t1"), [1.0, 0.0, 0.0, 0.0])


# ------------------------------------------------------------------ §4.5.4 生命周期

def test_remove_link_keeps_mention_count_in_sync(db):
    config = make_config()
    store = EntityStore(db, config)
    entity = store.create(Scope(tenant_id="t1"), "kubectl", "tool", [1.0, 0.0, 0.0, 0.0], "mem_01")
    store.append_link(entity.id, "mem_02")

    assert store.remove_link(entity.id, "mem_01") is True
    assert store.remove_link(entity.id, "mem_01") is False
    refreshed = store.get(entity.id)
    assert refreshed.linked_memory_ids == ("mem_02",)
    assert refreshed.mention_count == 1
    assert [record.id for record in store.entities_linking(Scope(tenant_id="t1"), "mem_02")] == [entity.id]
    assert store.entities_linking(Scope(tenant_id="t1"), "mem_01") == []
