"""§5.1 原子事实写入管道测试：抽取闸门、去重、向量、链接降级、删除清理。"""

from __future__ import annotations

import pytest

from ams.config import Config
from ams.entities import EntityStore
from ams.errors import LLMUnavailableError, SchemaValidationError
from ams.memories import (
    FactWriter,
    MemoryStore,
    conversation_text,
    memory_hash,
    parse_facts,
)
from ams.scope import Scope
from ams.storage import Database
from ams.text import lemmatize

DIM = 4

FACT_MARKER = "原子事实抽取器"
ENTITY_MARKER = "实体抽取器"


class FakeEmbeddings:
    dim = DIM

    def __init__(self, table: dict[str, list[float]] | None = None, default: list[float] | None = None) -> None:
        self.table = table or {}
        self.default = default or [1.0, 0.0, 0.0, 0.0]
        self.batches: list[list[str]] = []

    def embed(self, texts):
        self.batches.append(list(texts))
        return [list(self.table.get(text, self.default)) for text in texts]


class RoutedLLM:
    """按提示词区分「原子事实抽取」与「实体抽取」两条旁路调用。"""

    def __init__(
        self,
        *,
        facts=None,
        entities=None,
        fact_error: Exception | None = None,
        entity_error: Exception | None = None,
    ) -> None:
        self.facts = {"facts": []} if facts is None else facts
        self.entities = {"entities": []} if entities is None else entities
        self.fact_error = fact_error
        self.entity_error = entity_error
        self.calls: list[str] = []

    def complete_json(self, *, system: str, user: str, timeout_ms: int):
        if FACT_MARKER in system:
            self.calls.append("fact")
            if self.fact_error is not None:
                raise self.fact_error
            return self.facts
        if ENTITY_MARKER in system:
            self.calls.append("entity")
            if self.entity_error is not None:
                raise self.entity_error
            return self.entities
        raise AssertionError(f"未知提示词：{system[:40]}")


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


@pytest.fixture()
def writer_factory(db):
    def build(llm, embeddings=None, config=None):
        config = config or make_config()
        return FactWriter(db, config, llm, embeddings or FakeEmbeddings())

    return build


SCOPE = Scope(tenant_id="t1", user_id="u1")


# ------------------------------------------------------------------ 抽取闸门

def test_parse_facts_drops_blank_long_and_duplicate_entries():
    long_fact = "长" * 1500
    facts = parse_facts(
        {"facts": ["用户对花生过敏", "  ", long_fact, "用户对花生过敏", {"data": "项目代号是 Apollo"}]}
    )
    assert facts == ["用户对花生过敏", "项目代号是 Apollo"]


def test_parse_facts_rejects_non_list_payload():
    with pytest.raises(SchemaValidationError):
        parse_facts({"facts": "不是数组"})


def test_conversation_text_renders_roles():
    text = conversation_text([{"role": "user", "content": "我花生过敏"}, {"role": "assistant", "content": "已记录"}])
    assert text == "user: 我花生过敏\nassistant: 已记录"


def test_memory_hash_ignores_surrounding_and_repeated_whitespace():
    assert memory_hash("  用户 对 花生过敏 \n") == memory_hash("用户   对  花生过敏")


# ------------------------------------------------------------------ 端到端写入

def test_add_fact_writes_memories_vectors_and_links(db, writer_factory):
    llm = RoutedLLM(
        facts={"facts": ["用户对花生过敏", "用户的项目代号是 Apollo"]},
        entities={"entities": [{"name": "Apollo", "type": "project"}]},
    )
    result = writer_factory(llm).write("我在 Apollo 项目，花生过敏", SCOPE, "user")

    assert result.written == 2
    assert result.extracted == 2
    assert result.duplicates == 0

    store = MemoryStore(db, make_config())
    for memory_id in result.memory_ids:
        record = store.get(memory_id)
        assert record is not None
        assert record.attributed_to == "user"
        assert record.memory_type == "atomic_fact"
        assert record.entity_link_status == "linked"
        assert record.text_lemmatized == lemmatize(record.data)
        assert len(store.vector_of(memory_id) or []) == DIM

    entity_store = EntityStore(db, make_config())
    apollo = entity_store.get_by_name(SCOPE, "Apollo")
    assert apollo is not None
    assert set(apollo.linked_memory_ids) == set(result.memory_ids)


def test_add_fact_returns_memory_ids_per_spec(db, writer_factory):
    llm = RoutedLLM(facts={"facts": ["用户偏好深色主题"]})
    ids = writer_factory(llm).add_fact([{"role": "user", "content": "我喜欢深色主题"}], SCOPE)
    assert len(ids) == 1
    assert ids[0].startswith("mem_")


def test_duplicate_facts_are_not_written_twice(db, writer_factory):
    llm = RoutedLLM(facts={"facts": ["用户对花生过敏"]})
    writer = writer_factory(llm)

    first = writer.write("我花生过敏", SCOPE)
    second = writer.write("我确实花生过敏", SCOPE)

    assert first.written == 1
    assert second.written == 0
    assert second.duplicates == 1
    assert db.scalar("SELECT count(*) FROM memories") == 1


def test_batch_internal_duplicates_collapse_to_one_row(db, writer_factory):
    llm = RoutedLLM(facts={"facts": ["用户对花生过敏", "用户对花生过敏"]})
    result = writer_factory(llm).write("我花生过敏", SCOPE)
    assert result.written == 1
    assert db.scalar("SELECT count(*) FROM memories") == 1


def test_same_fact_in_different_tenants_is_kept_twice(db, writer_factory):
    llm = RoutedLLM(facts={"facts": ["用户对花生过敏"]})
    writer = writer_factory(llm)
    writer.write("我花生过敏", Scope(tenant_id="t1"))
    writer.write("我花生过敏", Scope(tenant_id="t2"))
    assert db.scalar("SELECT count(*) FROM memories") == 2


def test_extraction_failure_raises_and_writes_nothing(db, writer_factory):
    llm = RoutedLLM(fact_error=LLMUnavailableError("side llm down"))
    with pytest.raises(LLMUnavailableError):
        writer_factory(llm).write("我花生过敏", SCOPE)
    assert db.scalar("SELECT count(*) FROM memories") == 0


def test_malformed_extraction_output_writes_nothing(db, writer_factory):
    llm = RoutedLLM(facts={"facts": "不是数组"})
    with pytest.raises(SchemaValidationError):
        writer_factory(llm).write("我花生过敏", SCOPE)
    assert db.scalar("SELECT count(*) FROM memories") == 0


def test_no_facts_means_no_embedding_call(db, writer_factory):
    embeddings = FakeEmbeddings()
    writer_factory(RoutedLLM(facts={"facts": []}), embeddings).write("你好", SCOPE)
    assert embeddings.batches == []


def test_entity_extraction_failure_degrades_without_losing_fact(db, writer_factory):
    llm = RoutedLLM(
        facts={"facts": ["用户对花生过敏"]},
        entity_error=LLMUnavailableError("ner down"),
    )
    result = writer_factory(llm).write("我花生过敏", SCOPE)

    assert result.written == 1
    assert result.link_statuses[result.memory_ids[0]] == "skipped"
    record = MemoryStore(db, make_config()).get(result.memory_ids[0])
    assert record is not None
    assert record.entity_link_status == "skipped"


def test_blank_conversation_writes_nothing(db, writer_factory):
    llm = RoutedLLM(facts={"facts": ["不该被抽取"]})
    result = writer_factory(llm).write("   ", SCOPE)
    assert result.written == 0
    assert llm.calls == []


def test_invalid_attributed_to_rejected(db, writer_factory):
    with pytest.raises(SchemaValidationError):
        writer_factory(RoutedLLM()).write("我花生过敏", SCOPE, "someone")


def test_project_scoped_facts_do_not_leak_across_projects(db, writer_factory):
    llm = RoutedLLM(facts={"facts": ["部署要先用 kustomize"]})
    writer = writer_factory(llm)
    writer.write("部署流程", Scope(tenant_id="t1", project_id="proj_a"))
    writer.write("部署流程", Scope(tenant_id="t1", project_id="proj_b"))
    assert db.scalar("SELECT count(*) FROM memories") == 2


# ------------------------------------------------------------------ 删除清理（§4.5.4）

def test_deleting_memory_removes_entity_links(db, writer_factory):
    llm = RoutedLLM(
        facts={"facts": ["kubectl 排查故障"]},
        entities={"entities": [{"name": "kubectl", "type": "tool"}]},
    )
    result = writer_factory(llm).write("用 kubectl 排查", SCOPE)
    memory_id = result.memory_ids[0]

    store = MemoryStore(db, make_config())
    entity_store = EntityStore(db, make_config())
    entity = entity_store.get_by_name(SCOPE, "kubectl")
    assert entity is not None
    assert entity.mention_count == 1

    assert store.hard_delete(memory_id, SCOPE, confirm=True).ok is True
    refreshed = entity_store.get(entity.id)
    assert refreshed is not None
    assert refreshed.linked_memory_ids == ()
    assert refreshed.mention_count == 0
    assert store.exists(memory_id) is False
