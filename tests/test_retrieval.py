"""检索测试：语义路、实体路、RRF 融合（§7.1、§7.1.1、§7.2、§7.2.1）。

用可控的假嵌入：向量直接决定余弦，从而把排名和分数写成可断言的常量。
"""

from __future__ import annotations

import math

import pytest

from ams.config import Config
from ams.embeddings import entity_text
from ams.entities import EntityMention, EntityStore
from ams.retrieval import entity_path, semantic
from ams.retrieval.fusion import rrf_fuse
from ams.retrieval.types import RankedPath
from ams.scope import Scope
from ams.storage import Database, vec_index
from ams.storage.vectors import encode
from ams.text import lemmatize

DIM = 4


class FakeEmbeddings:
    dim = DIM

    def __init__(self, table: dict[str, list[float]] | None = None, default: list[float] | None = None) -> None:
        self.table = table or {}
        self.default = default or [1.0, 0.0, 0.0, 0.0]

    def embed(self, texts):
        return [list(self.table.get(text, self.default)) for text in texts]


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
def config() -> Config:
    return make_config()


@pytest.fixture()
def db(tmp_path, config):
    database = Database(config.with_overrides(db_path=str(tmp_path / "ams.sqlite3"))).open()
    yield database
    database.close()


def add_memory(
    db: Database,
    memory_id: str,
    vector: list[float],
    scope: Scope | None = None,
    memory_type: str = "atomic_fact",
    text: str = "记忆内容",
    use_index: bool = True,
) -> str:
    scope = scope or Scope(tenant_id="t1")
    columns = scope.columns()
    db.write(
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, "
        "tenant_id, user_id, agent_id, project_id, attributed_to, vector, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'user', ?, '2026-12-05T10:00:00Z')",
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
            encode(vector),
        ),
    )
    if use_index:
        vec_index.upsert_memory(db, memory_id, scope.tenant_id, vector)
    return memory_id


def unit(cos: float) -> list[float]:
    return [cos, math.sqrt(max(0.0, 1.0 - cos * cos)), 0.0, 0.0]


# ------------------------------------------------------------------ 语义路

def test_semantic_orders_by_similarity_and_isolates_tenant(db, config):
    embeddings = FakeEmbeddings({"查询": [1.0, 0.0, 0.0, 0.0]})
    add_memory(db, "m_far", unit(0.6))
    add_memory(db, "m_near", unit(0.99))
    add_memory(db, "m_mid", unit(0.9))
    add_memory(db, "m_other_tenant", unit(1.0), Scope(tenant_id="t2"))

    path = semantic.search(db, config, embeddings, Scope(tenant_id="t1"), "查询")

    assert path.ids == ("m_near", "m_mid", "m_far")
    assert "m_other_tenant" not in path.ids
    assert path.scores["m_near"] > path.scores["m_mid"] > path.scores["m_far"]


def test_semantic_excludes_non_retrievable_types(db, config):
    embeddings = FakeEmbeddings({"查询": [1.0, 0.0, 0.0, 0.0]})
    add_memory(db, "m_fact", unit(0.9))
    add_memory(db, "m_procedure", unit(1.0), memory_type="procedural_memory")

    path = semantic.search(db, config, embeddings, Scope(tenant_id="t1"), "查询")

    assert path.ids == ("m_fact",)


def test_semantic_respects_project_scope(db, config):
    embeddings = FakeEmbeddings({"查询": [1.0, 0.0, 0.0, 0.0]})
    add_memory(db, "m_a", unit(0.9), Scope(tenant_id="t1", project_id="proj_a"))
    add_memory(db, "m_b", unit(0.95), Scope(tenant_id="t1", project_id="proj_b"))
    add_memory(db, "m_global", unit(0.8))

    path = semantic.search(db, config, embeddings, Scope(tenant_id="t1", project_id="proj_a"), "查询")

    assert path.ids == ("m_a",)


def test_semantic_falls_back_to_scan_when_index_disabled(db, config):
    embeddings = FakeEmbeddings({"查询": [1.0, 0.0, 0.0, 0.0]})
    add_memory(db, "m_near", unit(0.99), use_index=False)
    add_memory(db, "m_far", unit(0.5), use_index=False)

    via_index = semantic.search(db, config, embeddings, Scope(tenant_id="t1"), "查询")
    db.vec_enabled = False
    via_scan = semantic.search(db, config, embeddings, Scope(tenant_id="t1"), "查询")

    assert via_index.ids == via_scan.ids == ("m_near", "m_far")


def test_semantic_oversample_survives_scope_filtering(db, config):
    """KNN 只能按租户分区过滤，其余 scope 分量在应用层筛：必须过采样，否则会不足 N 条。"""
    embeddings = FakeEmbeddings({"查询": [1.0, 0.0, 0.0, 0.0]})
    for index in range(8):
        add_memory(db, f"m_other_{index}", unit(0.999), Scope(tenant_id="t1", project_id="proj_z"))
    add_memory(db, "m_a", unit(0.2), Scope(tenant_id="t1", project_id="proj_a"))
    add_memory(db, "m_a2", unit(0.1), Scope(tenant_id="t1", project_id="proj_a"))

    path = semantic.search(
        db, config, embeddings, Scope(tenant_id="t1", project_id="proj_a"), "查询", top_n=2
    )

    assert path.ids == ("m_a", "m_a2")


def test_semantic_returns_empty_for_blank_query(db, config):
    assert semantic.search(db, config, FakeEmbeddings(), Scope(tenant_id="t1"), "  ").ids == ()


# ------------------------------------------------------------------ 实体路

def add_entity(store: EntityStore, config: Config, name: str, vector: list[float], memory_id: str, scope: Scope | None = None):
    return store.create(scope or Scope(tenant_id="t1"), name, "tool", vector, memory_id)


def test_entity_path_scores_are_union_with_weighted_sum(db, config):
    store = EntityStore(db, config)
    entity = add_entity(store, config, "kubectl", [1.0, 0.0, 0.0, 0.0], "m_1")
    store.append_link(entity.id, "m_2")
    add_memory(db, "m_1", unit(0.5))
    add_memory(db, "m_2", unit(0.5))
    no_idf = config.with_overrides(entity_idf_enabled=False)
    embeddings = FakeEmbeddings({entity_text("kubectl", "tool", config): [1.0, 0.0, 0.0, 0.0]})

    path = entity_path.search(
        db, no_idf, embeddings, Scope(tenant_id="t1"), [EntityMention("kubectl", "tool")]
    )

    assert set(path.ids) == {"m_1", "m_2"}
    assert path.scores["m_1"] == pytest.approx(path.scores["m_2"])


def test_entity_path_idf_floor_empties_tiny_corpus(db, config):
    """idf 截到 0 的直接后果：语料过小（N 小、mention_count 大）时实体路不产出候选。"""
    store = EntityStore(db, config)
    entity = add_entity(store, config, "kubectl", unit(1.0), "m_1")
    store.append_link(entity.id, "m_2")
    add_memory(db, "m_1", unit(0.5))
    add_memory(db, "m_2", unit(0.5))
    embeddings = FakeEmbeddings({entity_text("kubectl", "tool", config): [1.0, 0.0, 0.0, 0.0]})

    path = entity_path.search(
        db, config, embeddings, Scope(tenant_id="t1"), [EntityMention("kubectl", "tool")]
    )

    assert path.ids == ()


def test_entity_path_ranks_rare_entities_higher_by_idf(db, config):
    store = EntityStore(db, config)
    rare = add_entity(store, config, "kubectl", unit(1.0), "m_rare")
    common = add_entity(store, config, "生产环境", unit(0.99), "m_common")
    add_memory(db, "m_rare", unit(0.5))
    add_memory(db, "m_common", unit(0.5))
    for index in range(4):  # mention_count: rare=1, common=5
        store.append_link(common.id, f"m_filler_{index}")
    for index in range(18):  # 抬高 N，让 idf 保持为正
        add_entity(store, config, f"filler_{index}", [0.0, 0.0, 0.0, 1.0], f"m_noise_{index}")

    embeddings = FakeEmbeddings(
        {
            entity_text("kubectl", "tool", config): [1.0, 0.0, 0.0, 0.0],
            entity_text("生产环境", "tool", config): [0.99, 0.141, 0.0, 0.0],
        }
    )
    path = entity_path.search(
        db,
        config,
        embeddings,
        Scope(tenant_id="t1"),
        [EntityMention("kubectl", "tool"), EntityMention("生产环境", "tool")],
    )

    assert path.ids[0] == "m_rare"
    assert path.scores["m_rare"] > path.scores["m_common"]
    assert store.get(rare.id).mention_count == 1
    assert store.get(common.id).mention_count == 5


def test_entity_path_skips_entities_below_threshold(db, config):
    store = EntityStore(db, config)
    add_entity(store, config, "React", [0.0, 0.0, 1.0, 0.0], "m_react")
    for index in range(18):
        add_entity(store, config, f"filler_{index}", [0.0, 0.0, 0.0, 1.0], f"m_noise_{index}")

    embeddings = FakeEmbeddings({entity_text("kubectl", "tool", config): [1.0, 0.0, 0.0, 0.0]})
    path = entity_path.search(db, config, embeddings, Scope(tenant_id="t1"), [EntityMention("kubectl", "tool")])

    assert path.ids == ()


def test_entity_path_drops_dangling_links(db, config):
    store = EntityStore(db, config)
    entity = add_entity(store, config, "kubectl", unit(1.0), "m_1")
    store.append_link(entity.id, "m_deleted")
    for index in range(18):
        add_entity(store, config, f"filler_{index}", [0.0, 0.0, 0.0, 1.0], f"m_noise_{index}")

    embeddings = FakeEmbeddings({entity_text("kubectl", "tool", config): [1.0, 0.0, 0.0, 0.0]})
    path = entity_path.search(db, config, embeddings, Scope(tenant_id="t1"), [EntityMention("kubectl", "tool")])

    assert "m_deleted" not in path.ids
    assert "m_deleted" in path.dangling_ids


def test_entity_path_dangling_check_is_tenant_scoped(db, config):
    """悬空判定只认本租户：别的租户里同 ID 的记忆不能把悬空引用洗白。"""
    store = EntityStore(db, config)
    entity = add_entity(store, config, "kubectl", unit(1.0), "m_1")
    store.append_link(entity.id, "m_shared_id")
    add_memory(db, "m_1", unit(1.0))
    for index in range(18):
        add_entity(store, config, f"filler_{index}", [0.0, 0.0, 0.0, 1.0], f"m_noise_{index}")
    add_memory(db, "m_shared_id", unit(1.0), Scope(tenant_id="t2"))

    embeddings = FakeEmbeddings({entity_text("kubectl", "tool", config): [1.0, 0.0, 0.0, 0.0]})
    path = entity_path.search(db, config, embeddings, Scope(tenant_id="t1"), [EntityMention("kubectl", "tool")])

    assert path.ids == ("m_1",)
    assert path.dangling_ids == ("m_shared_id",)  # t2 里存在不算数


def test_entity_path_without_query_entities_is_empty(db, config):
    assert entity_path.search(db, config, FakeEmbeddings(), Scope(tenant_id="t1"), []).ids == ()


def test_entity_path_respects_project_scope(db, config):
    store = EntityStore(db, config)
    entity = add_entity(store, config, "kubectl", unit(1.0), "m_other_project", Scope(tenant_id="t1", project_id="proj_b"))
    for index in range(18):
        add_entity(store, config, f"filler_{index}", [0.0, 0.0, 0.0, 1.0], f"m_noise_{index}")
    db.write(
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id, "
        "project_id, attributed_to, created_at) VALUES (?, 'atomic_fact', ?, ?, ?, 't1', 'proj_b', 'user', ?)",
        ("m_other_project", "kubectl", "hash_pb", "kubectl", "2026-12-05T10:00:00Z"),
    )
    embeddings = FakeEmbeddings({entity_text("kubectl", "tool", config): [1.0, 0.0, 0.0, 0.0]})

    path = entity_path.search(
        db, config, embeddings, Scope(tenant_id="t1", project_id="proj_a"), [EntityMention("kubectl", "tool")]
    )

    assert "m_other_project" not in path.ids
    assert path.dangling_ids == ()  # 记忆存在，只是跨了作用域，不算悬空
    assert entity.mention_count == 1


# ------------------------------------------------------------------ RRF

def flat_config(**overrides) -> Config:
    base = dict(rrf_w_sem=1.0, rrf_w_bm25=1.0, rrf_w_ent=1.0, rrf_w_rule=1.0)
    base.update(overrides)
    return make_config(**base)


def test_rrf_score_is_weight_over_k_plus_rank():
    config = flat_config()
    paths = [
        RankedPath("sem", ("m1", "m2")),
        RankedPath("bm25", ("m2", "m1")),
    ]
    hits = rrf_fuse(paths, config)
    by_id = {hit.memory_id: hit for hit in hits}

    k = config.rrf_k
    assert by_id["m1"].score == pytest.approx(1 / (k + 1) + 1 / (k + 2))
    assert by_id["m2"].score == pytest.approx(1 / (k + 2) + 1 / (k + 1))
    assert by_id["m1"].ranks == {"sem": 1, "bm25": 2}


def test_rrf_records_each_path_rank_and_sorts_desc():
    config = flat_config(rrf_w_ent=0.3)
    paths = [
        RankedPath("sem", ("m_hi", "m_lo")),
        RankedPath("bm25", ("m_lo",)),
        RankedPath("ent", ("m_mid",)),
    ]
    hits = rrf_fuse(paths, config)

    assert hits[0].memory_id == "m_lo"  # 两路共识
    assert hits[0].ranks == {"sem": 2, "bm25": 1}
    assert {hit.memory_id for hit in hits} == {"m_hi", "m_lo", "m_mid"}


def test_soft_cap_limits_dominant_memory_across_three_paths():
    config = flat_config()
    paths = [
        RankedPath("sem", ("m_all", "m2")),
        RankedPath("bm25", ("m_all", "m3")),
        RankedPath("ent", ("m_all", "m4")),
    ]
    hits = rrf_fuse(paths, config)
    by_id = {hit.memory_id: hit for hit in hits}
    k = config.rrf_k

    assert by_id["m_all"].score == pytest.approx(config.rrf_overlap_soft_cap_ratio * (1 / (k + 2)))
    assert hits[0].memory_id == "m_all"  # 仍然第一，只是不再垄断


def test_soft_cap_disabled_keeps_raw_scores():
    config = flat_config(rrf_overlap_soft_cap_enabled=False)
    paths = [
        RankedPath("sem", ("m_all", "m2")),
        RankedPath("bm25", ("m_all", "m3")),
        RankedPath("ent", ("m_all", "m4")),
    ]
    hits = {hit.memory_id: hit for hit in rrf_fuse(paths, config)}
    assert hits["m_all"].score == pytest.approx(3 / (config.rrf_k + 1))


def test_soft_cap_not_applied_below_path_threshold():
    config = flat_config()
    paths = [RankedPath("sem", ("m_all",)), RankedPath("bm25", ("m_all",))]
    hits = {hit.memory_id: hit for hit in rrf_fuse(paths, config)}
    assert hits["m_all"].score == pytest.approx(2 / (config.rrf_k + 1))


def test_zero_weight_path_is_ignored():
    config = flat_config(rrf_w_ent=0.0)
    hits = rrf_fuse([RankedPath("ent", ("m1",)), RankedPath("sem", ("m2",))], config)
    assert [hit.memory_id for hit in hits] == ["m2"]
