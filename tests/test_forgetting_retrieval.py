"""检索层排除规则与衰减因子（增量改造指令 §2.1、§2.3、P3 验收）。

两条主线：

1. **排除是查询层的 WHERE**：过期 / 取代 / 软删除的记忆在语义路、BM25 路、
   实体路都不出现；实体路不需要额外过滤——软删除已把链接迁走。
2. **衰减只改排序不改召回**：开启前后 ID 集合完全相同；关闭时分数与融合结果逐条一致。
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from ams.clock import utc_now_iso
from ams.config import Config
from ams.embeddings import entity_text
from ams.entities.extract import EntityMention
from ams.entities.store import EntityStore
from ams.retrieval import Bm25Index
from ams.retrieval import search as retrieval_search
from ams.retrieval.decay import decay_scale
from ams.retrieval.semantic import search as semantic_search
from ams.memories.store import MemoryStore
from ams.scope import Scope
from ams.service import Ams
from ams.storage import vec_index
from ams.storage.db import Database
from ams.storage.vectors import encode
from ams.text.tokenize import lemmatize

DIM = 4
SCOPE = Scope(tenant_id="t1")
VECTOR = [1.0, 0.0, 0.0, 0.0]
OLD = "2020-01-01T00:00:00Z"
NOW = "2026-12-05T10:00:00Z"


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


class FakeEmbeddings:
    dim = DIM

    def __init__(self, table=None):
        self.table = table or {}

    def embed(self, texts):
        return [list(self.table.get(text, VECTOR)) for text in texts]


class FakeQueryModel:
    def __init__(self, *, entities=None, task_type=None):
        self.entities = entities or []
        self.task_type = task_type

    def extract_entities(self, query):
        return list(self.entities)

    def infer_task_type(self, query):
        return self.task_type


@pytest.fixture()
def config(tmp_path) -> Config:
    return make_config(tmp_path)


@pytest.fixture()
def db(config: Config) -> Database:
    database = Database(config).open()
    yield database
    database.close()


def add_memory(
    db: Database,
    memory_id: str,
    text: str,
    *,
    created_at: str = NOW,
    last_accessed_at: str | None = None,
    access_count: int = 0,
    memory_type: str = "atomic_fact",
    severity: str | None = None,
    expires_at: str | None = None,
    superseded_by: str | None = None,
    vector: list[float] | None = None,
) -> str:
    columns = SCOPE.columns()
    db.write(
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id, "
        "user_id, agent_id, project_id, attributed_to, severity, expires_at, superseded_by, "
        "last_accessed_at, access_count, vector, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'agent', ?, ?, ?, ?, ?, ?, ?)",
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
            expires_at,
            superseded_by,
            last_accessed_at,
            access_count,
            encode(vector or VECTOR),
            created_at,
        ),
    )
    vec_index.upsert_memory(db, memory_id, columns["tenant_id"], vector or VECTOR)
    return memory_id


def run_search(db, config, *, query="部署 故障", include_forgotten=False, **kwargs):
    return retrieval_search(
        db=db,
        config=config,
        embeddings=FakeEmbeddings(),
        scope=SCOPE,
        query=query,
        query_models=FakeQueryModel(),
        bm25_index=Bm25Index(config),
        include_forgotten=include_forgotten,
        **kwargs,
    )


# ---------------------------------------------------------------- 查询层排除


def test_expired_superseded_and_forgotten_are_excluded(db, config):
    add_memory(db, "m_visible", "部署 故障 排查")
    add_memory(db, "m_expired", "部署 故障 排查", expires_at="2020-01-01T00:00:00Z")
    add_memory(db, "m_superseded", "部署 故障 排查", superseded_by="m_visible")
    add_memory(db, "m_forgotten", "部署 故障 排查")
    MemoryStore(db, config).soft_delete("m_forgotten", SCOPE)

    result = run_search(db, config)

    assert [hit.memory_id for hit in result.memories] == ["m_visible"]
    assert set(result.scores) == {"m_visible"}


def test_exclusion_happens_inside_each_path(db, config):
    add_memory(db, "m_visible", "部署 故障 排查")
    add_memory(db, "m_expired", "部署 故障 排查", expires_at="2020-01-01T00:00:00Z")
    add_memory(db, "m_superseded", "部署 故障 排查", superseded_by="m_visible")
    add_memory(db, "m_forgotten", "部署 故障 排查")
    MemoryStore(db, config).soft_delete("m_forgotten", SCOPE)

    semantic = semantic_search(db, config, FakeEmbeddings(), SCOPE, "部署 故障")
    bm25 = Bm25Index(config).search(db, SCOPE, ["部署"])

    assert semantic.ids == ("m_visible",)
    assert bm25.ids == ("m_visible",)


def test_future_expiry_stays_visible(db, config):
    add_memory(db, "m_future", "部署 故障 排查", expires_at="2099-01-01T00:00:00Z")

    result = run_search(db, config)

    assert [hit.memory_id for hit in result.memories] == ["m_future"]


def test_include_forgotten_returns_everything(db, config):
    add_memory(db, "m_visible", "部署 故障 排查")
    add_memory(db, "m_expired", "部署 故障 排查", expires_at="2020-01-01T00:00:00Z")
    add_memory(db, "m_superseded", "部署 故障 排查", superseded_by="m_visible")
    add_memory(db, "m_forgotten", "部署 故障 排查")
    MemoryStore(db, config).soft_delete("m_forgotten", SCOPE)

    result = run_search(db, config, include_forgotten=True)

    assert {hit.memory_id for hit in result.memories} == {
        "m_visible",
        "m_expired",
        "m_superseded",
        "m_forgotten",
    }


def test_entity_path_drops_soft_deleted_links_naturally(db, config):
    """软删除把链接迁走后，实体路不需要额外过滤就已经看不到它。"""
    add_memory(db, "m_linked", "kubectl 使用 说明", vector=[0.0, 1.0, 0.0, 0.0])
    entity = EntityStore(db, config).create(
        SCOPE, "kubectl", "tool", [1.0, 0.0, 0.0, 0.0], "m_linked"
    )
    # 实体总数 ≥ 4 时 idf 才为正，实体路才会真正产出候选（ADR I8）
    entities = EntityStore(db, config)
    for index, vector in enumerate(([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0])):
        add_memory(db, f"m_filler_{index}", f"无关 记忆 {index}", vector=vector)
        entities.create(SCOPE, f"filler-{index}", "tool", vector, f"m_filler_{index}")
    embeddings = FakeEmbeddings({entity_text("kubectl", "tool", config): [1.0, 0.0, 0.0, 0.0]})
    model = FakeQueryModel(entities=[EntityMention("kubectl", "tool")])

    before = retrieval_search(
        db=db, config=config, embeddings=embeddings, scope=SCOPE,
        query="kubectl 怎么用", query_models=model, bm25_index=Bm25Index(config),
    )
    MemoryStore(db, config).soft_delete("m_linked", SCOPE)
    after = retrieval_search(
        db=db, config=config, embeddings=embeddings, scope=SCOPE,
        query="kubectl 怎么用", query_models=model, bm25_index=Bm25Index(config),
    )

    linked_hit = next(hit for hit in before.memories if hit.memory_id == "m_linked")
    assert "ent" in linked_hit.ranks  # 实体路确实把它带进来了
    assert entity.mention_count == 1
    assert "m_linked" not in after.scores
    assert EntityStore(db, config).get(entity.id).forgotten_memory_ids == ("m_linked",)


# ---------------------------------------------------------------- 衰减


def test_decay_disabled_matches_fused_scores(db, config):
    add_memory(db, "m_a", "部署 故障 排查", created_at=OLD)
    add_memory(db, "m_b", "部署 故障 排查", created_at=NOW)

    plain = run_search(db, config)
    also_plain = run_search(db, config.with_overrides(decay_enabled=False))

    assert [hit.memory_id for hit in plain.memories] == [
        hit.memory_id for hit in also_plain.memories
    ]
    assert plain.scores == also_plain.scores


def test_decay_changes_order_but_not_recall(db, config):
    # m_a 相关性更强（词频 2）但非常陈旧；m_b 相关性弱但刚刚被访问
    add_memory(db, "m_a", "部署 部署 故障", created_at=OLD)
    add_memory(db, "m_b", "部署", created_at=OLD, last_accessed_at=utc_now_iso(), access_count=5)

    plain = run_search(db, config)
    decayed = run_search(
        db,
        config.with_overrides(
            decay_enabled=True,
            decay_weight=1.0,
            decay_half_life_days=1.0,
            decay_scale_min=0.1,
        ),
    )

    assert [hit.memory_id for hit in plain.memories] == ["m_a", "m_b"]
    assert [hit.memory_id for hit in decayed.memories] == ["m_b", "m_a"]
    # 召回集不变：只是顺序变了
    assert set(decayed.scores) == set(plain.scores)
    assert decayed.scores["m_b"] > decayed.scores["m_a"]


def test_decay_scale_stays_within_bounds(config):
    moment = datetime(2026, 12, 5, tzinfo=timezone.utc)
    cold = decay_scale(
        last_activity_at=OLD, access_count=0, config=config, moment=moment
    )
    fresh = decay_scale(
        last_activity_at=utc_now_iso(), access_count=0, config=config, moment=moment
    )
    saturated = decay_scale(
        last_activity_at=OLD,
        access_count=int(config.decay_access_saturation) * 10,
        config=config,
        moment=moment,
    )

    assert config.decay_scale_min <= cold <= config.decay_scale_max
    assert 0.5 < config.decay_scale_min  # 默认温和：最冷也不接近零
    assert fresh > cold
    assert saturated > cold  # 频次能补偿陈旧，但不会突破上界
    assert saturated <= config.decay_scale_max


def test_decay_uses_created_at_when_never_accessed(config):
    moment = datetime(2026, 12, 5, tzinfo=timezone.utc)
    never = decay_scale(last_activity_at=OLD, access_count=0, config=config, moment=moment)
    just_written = decay_scale(
        last_activity_at=moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
        access_count=0,
        config=config,
        moment=moment,
    )
    used_and_fresh = decay_scale(
        last_activity_at=moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
        access_count=int(config.decay_access_saturation),
        config=config,
        moment=moment,
    )

    assert never == config.decay_scale_min
    assert never < just_written < config.decay_scale_max
    # 上界只在"既新又常用"时取到：新写入但没用过 ≠ 满分
    assert used_and_fresh == config.decay_scale_max


def test_decay_ignores_rule_entries(db, config, tmp_path):
    from ams.rules import rules_dir_for

    directory = rules_dir_for(tmp_path / "proj")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "deploy-rule.md").write_text(
        "---\nrule_id: deploy-rule\ntask_type: deployment\nseverity: high\n"
        "tags: [kubernetes]\n---\n\n# 教训\n\n- 先看 diff\n",
        encoding="utf-8",
    )
    add_memory(db, "m_a", "部署 故障 排查", created_at=OLD)
    model = FakeQueryModel(task_type="deployment")
    kwargs = dict(project_root=tmp_path / "proj")

    plain = retrieval_search(
        db=db, config=config, embeddings=FakeEmbeddings(), scope=SCOPE,
        query="部署 故障", query_models=model, bm25_index=Bm25Index(config), **kwargs
    )
    decayed = retrieval_search(
        db=db,
        config=config.with_overrides(decay_enabled=True, decay_half_life_days=1.0),
        embeddings=FakeEmbeddings(),
        scope=SCOPE,
        query="部署 故障",
        query_models=model,
        bm25_index=Bm25Index(config),
        **kwargs,
    )

    # 规则没有访问记录，不能被默认乘子凭空降权
    assert decayed.scores["deploy-rule"] == plain.scores["deploy-rule"]
    assert [hit.rule_id for hit in decayed.rules] == [hit.rule_id for hit in plain.rules]


# ---------------------------------------------------------------- 访问记录


@pytest.fixture()
def ams(config):
    service = Ams(config, object(), FakeEmbeddings())
    yield service
    service.close()


def test_only_injected_memories_get_access_records(ams):
    db = ams.db
    add_memory(db, "m_top", "部署 故障 排查 清单")
    add_memory(db, "m_dropped", "部署 故障 排查 清单 补充 说明")

    block = ams.inject("部署 故障", SCOPE, budget=20, record_access=True)  # 只装得下一条

    assert len(block.entries) == 1
    injected = block.entries[0].identifier
    # 异步：入队了但还没落库
    assert ams.queue.depth().get("queued", 0) == 1
    assert ams.get_memory(injected).access_count == 0

    ams.process_tasks()

    assert ams.get_memory(injected).access_count == 1
    assert ams.get_memory(injected).last_accessed_at is not None
    dropped = [m for m in ("m_top", "m_dropped") if m != injected][0]
    assert ams.get_memory(dropped).access_count == 0  # 候选集不记访问


def test_inject_does_not_write_by_default(ams):
    """读路径默认只读：不显式要求就不写队列、不改计数。"""
    add_memory(ams.db, "m1", "部署 故障 排查")

    block = ams.inject("部署 故障", SCOPE)

    assert block.entries
    assert ams.queue.depth() == {}
    assert ams.get_memory("m1").access_count == 0


def test_record_access_can_be_synchronous(ams):
    add_memory(ams.db, "m1", "部署 故障 排查")

    assert ams.record_access(["m1"], background=False) == 1
    assert ams.get_memory("m1").access_count == 1
    assert ams.queue.depth() == {}


def test_access_record_queue_is_capped(ams):
    """队列没人驱动时宁可暂停记录，也不让写量无限增长。"""
    capped = ams.configure(access_record_queue_cap=1)
    try:
        add_memory(ams.db, "m1", "部署 故障 排查")

        assert capped.record_access(["m1"]) is not None
        assert capped.record_access(["m1"]) is None  # 达到上限 → 跳过
        assert capped.queue.depth().get("queued", 0) == 1
    finally:
        capped.close()


def test_access_recording_skips_forgotten_memories(config, db):
    store = MemoryStore(db, config)
    add_memory(db, "m1", "部署 故障")
    store.soft_delete("m1", SCOPE)

    assert store.record_access(["m1"]) == 0
    assert store.get("m1").access_count == 0


def test_record_access_deduplicates_ids(config, db):
    store = MemoryStore(db, config)
    add_memory(db, "m1", "部署 故障")

    assert store.record_access(["m1", "m1", "m1"]) == 1
    assert store.get("m1").access_count == 1
