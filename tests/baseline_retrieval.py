"""改造前检索行为的黄金快照（§4.2 回归保护：衰减默认关闭时行为不变）。

本模块**只使用改造前就已存在的公开接口**构造场景，因此它生成的快照可以
代表"改造前的检索结果"。快照文件 ``fixtures/retrieval_baseline.json`` 由改造前的
代码生成，改造后由 ``tests/test_forgetting_regression.py`` 逐条比对。

重新生成（只应在确认检索行为**有意**变化后执行）::

    python tests/baseline_retrieval.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ams.config import Config
from ams.embeddings import entity_text
from ams.entities.extract import EntityMention
from ams.entities.store import EntityStore
from ams.retrieval import Bm25Index, SearchResult
from ams.retrieval import search as retrieval_search
from ams.rules import rules_dir_for
from ams.scope import Scope
from ams.storage import vec_index
from ams.storage.db import Database
from ams.storage.vectors import encode
from ams.text.tokenize import lemmatize

DIM = 4
GOLDEN_PATH = Path(__file__).with_name("fixtures") / "retrieval_baseline.json"

CREATED = "2026-12-05T10:00:00Z"
SCOPE = Scope(tenant_id="t1")
OTHER_SCOPE = Scope(tenant_id="t1", project_id="proj_x")


def make_config(**overrides: Any) -> Config:
    base = dict(
        db_path=":memory:",
        embedding_dim=DIM,
        side_llm_endpoint="http://side.local/v1",
        side_llm_model="side",
    )
    base.update(overrides)
    return Config(**base)


class FakeEmbeddings:
    """固定向量表；表外文本一律返回默认向量，保证多次运行完全一致。"""

    dim = DIM

    def __init__(self, table: dict[str, list[float]] | None = None) -> None:
        self.table = table or {}
        self.default = [1.0, 0.0, 0.0, 0.0]

    def embed(self, texts):
        return [list(self.table.get(text, self.default)) for text in texts]


class FakeQueryModel:
    def __init__(self, *, entities=None, task_type=None) -> None:
        self.entities = entities or []
        self.task_type = task_type

    def extract_entities(self, query):
        return list(self.entities)

    def infer_task_type(self, query):
        return self.task_type


def _insert_memory(
    db: Database,
    memory_id: str,
    text: str,
    vector: list[float],
    *,
    scope: Scope = SCOPE,
    memory_type: str = "atomic_fact",
    severity: str | None = None,
) -> None:
    columns = scope.columns()
    db.write(
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id, "
        "user_id, agent_id, project_id, attributed_to, severity, vector, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'user', ?, ?, ?)",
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
            encode(vector),
            CREATED,
        ),
    )
    vec_index.upsert_memory(db, memory_id, columns["tenant_id"], vector)


def _write_rule(project_root: Path, rule_id: str, *, task_type: str, severity: str, tags: str, body: str) -> None:
    directory = rules_dir_for(project_root)
    directory.mkdir(parents=True, exist_ok=True)
    text = (
        f"---\nrule_id: {rule_id}\ntask_type: {task_type}\nseverity: {severity}\n"
        f"tags: [{tags}]\n---\n\n{body}"
    )
    (directory / f"{rule_id}.md").write_text(text, encoding="utf-8")


def build_scenario(db: Database, config: Config, project_root: Path) -> None:
    """四路检索都能产出的最小场景；顺序与内容固定，任何改动都会让快照失配。"""
    _insert_memory(db, "m_k8s", "kubectl 排查 部署 故障", [1.0, 0.0, 0.0, 0.0])
    _insert_memory(db, "m_helm", "helm 升级 前 先 检查 values 文件", [0.9, 0.1, 0.0, 0.0])
    _insert_memory(
        db, "m_lesson", "部署 失败 先 回滚 再 排查", [0.8, 0.2, 0.0, 0.0],
        memory_type="lesson", severity="high",
    )
    _insert_memory(db, "m_long", "部署 检查 清单 " + "补" * 200, [0.7, 0.3, 0.0, 0.0])
    # 程序性记忆不进入检索候选池（只取 atomic_fact / lesson）
    _insert_memory(db, "m_proc", "部署 流程 步骤", [0.6, 0.4, 0.0, 0.0], memory_type="procedural_memory")
    # 不同 scope：不应对 SCOPE(t1) 的检索可见
    _insert_memory(db, "m_other", "kubectl 部署 故障", [1.0, 0.0, 0.0, 0.0], scope=OTHER_SCOPE)

    entities = EntityStore(db, config)
    kubectl = entities.create(SCOPE, "kubectl", "tool", [1.0, 0.0, 0.0, 0.0], "m_k8s")
    entities.append_link(kubectl.id, "m_helm")
    entities.create(SCOPE, "helm", "tool", [0.0, 1.0, 0.0, 0.0], "m_lesson")
    # 另两个不相关实体：把 N 抬到 4，kubectl 的 idf 才为正，实体路才会真正产出候选
    entities.create(SCOPE, "argocd", "tool", [0.0, 0.0, 1.0, 0.0], "m_long")
    entities.create(SCOPE, "prometheus", "tool", [0.0, 0.0, 0.0, 1.0], "m_lesson")

    _write_rule(
        project_root, "deploy-rule", task_type="deployment", severity="high", tags="kubernetes",
        body="# 教训\n\n- 部署前先看 diff\n",
    )
    _write_rule(
        project_root, "misc-rule", task_type="release", severity="medium", tags="kubernetes",
        body="# 教训\n\n- 回滚脚本要预演\n",
    )


CASES: tuple[dict[str, Any], ...] = (
    {"name": "default_budget", "budget": None},
    {"name": "tight_budget", "budget": 120},
    {"name": "without_project", "budget": None, "project_root": None},
)


def snapshot_case(db: Database, config: Config, project_root: Path, case: dict[str, Any]) -> dict[str, Any]:
    embeddings = FakeEmbeddings(
        {
            entity_text("kubectl", "tool", config): [1.0, 0.0, 0.0, 0.0],
            entity_text("helm", "tool", config): [0.0, 1.0, 0.0, 0.0],
        }
    )
    result: SearchResult = retrieval_search(
        db=db,
        config=config,
        embeddings=embeddings,
        scope=SCOPE,
        query="kubectl 部署 故障",
        project_root=case.get("project_root", project_root),
        query_models=FakeQueryModel(entities=[EntityMention("kubectl", "tool")], task_type="deployment"),
        bm25_index=Bm25Index(config),
        budget=case["budget"],
    )
    return {
        "rule_ids": [hit.rule_id for hit in result.rules],
        "memory_ids": [hit.memory_id for hit in result.memories],
        # ranks 与 scores 一并入快照：排序或融合只要动了一点就会失配
        "memory_ranks": {hit.memory_id: dict(sorted(hit.ranks.items())) for hit in result.memories},
        "scores": dict(sorted(result.scores.items())),
        "degraded": list(result.degraded),
        "rule_errors": list(result.rule_errors),
    }


def snapshot(db: Database, config: Config, project_root: Path) -> dict[str, Any]:
    return {
        case["name"]: snapshot_case(db, config, project_root, case)
        for case in CASES
    }


def build_and_snapshot(db: Database, config: Config, project_root: Path) -> dict[str, Any]:
    build_scenario(db, config, project_root)
    return snapshot(db, config, project_root)


def regenerate() -> dict[str, Any]:
    import tempfile

    config = make_config()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        database = Database(config.with_overrides(db_path=str(root / "ams.sqlite3"))).open()
        try:
            data = build_and_snapshot(database, config, root / "proj_a")
        finally:
            database.close()
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return data


if __name__ == "__main__":
    regenerate()
    print(f"已写入 {GOLDEN_PATH}")
