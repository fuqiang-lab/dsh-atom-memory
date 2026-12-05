"""用真实记忆库样本做验收（§12.3 中依赖真实数据的三项）。

样本：``tests/fixtures/real_memory_sample.json``（407 条 L2 摘要 + 300 个实体 + 原库 256 维向量），
由 ``python bench/extract_real_fixture.py`` 从 ``C:\\Users\\fuqia\\.dsh\\memory\\memory.db`` 只读导出。

阈值取自说明书 §12.3：
- 检索相关性：融合后 Top-5 命中率 ≥ 纯语义基线的 1.2 倍
- 实体链接：精确率 ≥ 0.85、召回率 ≥ 0.80
"""

from __future__ import annotations

import pytest

from bench.harness import FIXTURE, build_bench, load_fixture
from bench.metrics import entity_metrics, identity_recall, keyword_metrics

pytestmark = pytest.mark.skipif(
    not FIXTURE.is_file(),
    reason="缺少真实数据样本，先运行 python bench/extract_real_fixture.py",
)

RELEVANCE_RATIO_TARGET = 1.2      # §12.3
ENTITY_PRECISION_TARGET = 0.85    # §12.3
ENTITY_RECALL_TARGET = 0.80       # §12.3


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    instance = build_bench(tmp_path_factory.mktemp("real_data"))
    yield instance
    instance.ams.close()


@pytest.fixture(scope="module")
def report(bench):
    result = {
        "identity_recall_at_5": identity_recall(bench),
        **keyword_metrics(bench),
        **entity_metrics(bench),
    }
    print("\n[真实数据评测]")
    for key, value in result.items():
        print(f"  {key:26s} {value:.4f}" if isinstance(value, float) else f"  {key:26s} {value}")
    return result


# ------------------------------------------------------------------ 样本完整性

def test_fixture_shape(bench):
    fixture = load_fixture()
    assert fixture["embedding_dim"] == 256
    assert len(bench.episodes) >= 400 and len(bench.entities) >= 250
    assert len({episode["project_id"] for episode in bench.episodes}) >= 20
    for episode in bench.episodes[:5]:
        assert len(bench.embeddings.table[episode["summary"]]) == 256


def test_all_episodes_and_entities_are_imported(bench):
    assert bench.ams.db.scalar("SELECT count(*) FROM memories") == len(bench.episodes)
    assert bench.ams.db.scalar("SELECT count(*) FROM entities") == len(bench.entities)
    assert bench.ams.db.scalar("SELECT count(*) FROM memories WHERE vector IS NULL") == 0


# ------------------------------------------------------------------ A 身份检索

def test_identity_retrieval_finds_itself(bench, report):
    assert report["identity_recall_at_5"] >= 0.95


# ------------------------------------------------------------------ B 检索相关性

def test_fused_recall_beats_semantic_baseline(bench, report):
    """§12.3 的 1.2 倍口径只在基线低于 1/1.2≈0.833 时可达（召回率天花板是 1.0）。

    基线已经很高时退化为规模无关的误差下降，两个口径二选一，避免用不可达的门槛
    假装达标、也避免放宽到没有约束。
    """
    assert report["query_probes"] >= 60
    baseline = report["semantic_recall_at_5"]
    assert report["fused_recall_at_5"] >= baseline
    if baseline * RELEVANCE_RATIO_TARGET <= 1.0:
        assert report["fused_recall_at_5"] >= baseline * RELEVANCE_RATIO_TARGET
    else:
        assert report["error_reduction"] >= 0.5


def test_fused_recall_is_absolute_good(bench, report):
    assert report["fused_recall_at_5"] >= 0.9


# ------------------------------------------------------------------ C 实体链接

def test_entity_link_precision_meets_target(bench, report):
    assert report["entity_episodes"] >= 80
    assert report["entity_precision"] >= ENTITY_PRECISION_TARGET


def test_entity_link_recall_meets_target(bench, report):
    assert report["entity_recall"] >= ENTITY_RECALL_TARGET


# ------------------------------------------------------------------ 作用域

def test_scope_isolation_on_real_data(bench):
    """真实数据里项目跨得很大：某个项目的检索结果不得出现别的项目的记忆。"""
    project = bench.episodes[0]["project_id"]
    episode = bench.episodes[0]
    result = bench.ams.search(episode["summary"], bench.scope(episode), top_n=10)

    assert result.memories
    for hit in result.memories:
        owner = bench.ams.db.scalar("SELECT project_id FROM memories WHERE id = ?", (hit.memory_id,))
        assert owner == project
