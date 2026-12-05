"""DSH 记忆插件设置页所需 AMS 管理接口的测试（插件说明书 §13.4–§13.9）。

覆盖：列表分页 / 筛选 / 子串搜索 / 状态、编辑保留 ID 与迁移实体链接、重复检测、
图谱边权重与节点上限、快照导出（含向量、敏感字段剔除）、merge 去重、replace
确认门禁、scope 不匹配拒绝、以及导出 → 导入的数量 round-trip。
"""

from __future__ import annotations

import json

import pytest

from ams.config import Config
from ams.errors import (
    ApprovalRequiredError,
    DuplicateMemoryError,
    InvalidScopeError,
    SchemaValidationError,
)
from ams.memories.store import memory_hash
from ams.scope import Scope
from ams.service import Ams
from ams.text.tokenize import lemmatize

DIM = 4
SCOPE = Scope(tenant_id="t1", user_id="u1")
OTHER_SCOPE = Scope(tenant_id="t1", user_id="u2")

FACT_MARKER = "原子事实抽取器"
ENTITY_MARKER = "实体抽取器"


class FakeEmbeddings:
    """按文本查表返回向量；表外文本给默认向量，保证实体相似度可预测。"""

    dim = DIM

    def __init__(self, table: dict[str, list[float]] | None = None) -> None:
        self.table = table or {}
        self.default = [1.0, 0.0, 0.0, 0.0]
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return [list(self.table.get(text, self.default)) for text in texts]


class FakeLLM:
    """按提示词路由：事实抽取原样返回输入文本，实体抽取按文本中的关键词返回。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete_json(self, *, system: str, user: str, timeout_ms: int):
        if FACT_MARKER in system:
            self.calls.append("fact")
            text = user.split("对话：\n", 1)[1].split("\n\n请", 1)[0].strip()
            return {"facts": [text] if text else []}
        if ENTITY_MARKER in system:
            self.calls.append("entity")
            text = user.split("文本：\n", 1)[1].split("\n\n请", 1)[0]
            entities = []
            if "花生" in text:
                entities.append({"name": "花生", "type": "product"})
            if "坚果" in text:
                entities.append({"name": "坚果", "type": "product"})
            if "过敏" in text:
                entities.append({"name": "过敏", "type": "other"})
            return {"entities": entities}
        raise AssertionError(f"未知提示词：{system[:30]}")


def embed_table() -> dict[str, list[float]]:
    return {
        "product: 花生": [1.0, 0.0, 0.0, 0.0],
        "product: 坚果": [0.0, 1.0, 0.0, 0.0],
        "other: 过敏": [0.0, 0.0, 1.0, 0.0],
    }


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


@pytest.fixture()
def config(tmp_path) -> Config:
    return make_config(tmp_path)


@pytest.fixture()
def ams(config):
    service = Ams(config, FakeLLM(), FakeEmbeddings(embed_table()))
    yield service
    service.close()


def write_rule(ams: Ams, rule_id: str = "incident-priority") -> None:
    directory = ams.config.agents_home_path / "rules"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{rule_id}.md").write_text(
        "---\nrule_id: incident-priority\ntask_type: incident_response\n"
        "severity: high\ntags: [故障]\n---\n\n# 教训\n\n- 先看最近部署\n",
        encoding="utf-8",
    )


def write_skill(ams: Ams, name: str = "deploy-k8s-app") -> None:
    directory = ams.config.agents_home_path / "skills" / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text("# 部署\n\n1. 构建镜像\n", encoding="utf-8")
    (directory / ".consistency.json").write_text(
        json.dumps({"source_hash": "abc", "skill_content_hash": "def"}), encoding="utf-8"
    )


def set_created_at(ams: Ams, memory_id: str, created_at: str) -> None:
    ams.db.write("UPDATE memories SET created_at = ? WHERE id = ?", (created_at, memory_id))


# ================================================================== 列表


def test_list_memories_paginates_newest_first(ams):
    ids = [ams.add_fact(f"记忆条目 {index}", SCOPE).ids[0] for index in range(5)]
    for index, memory_id in enumerate(ids):
        set_created_at(ams, memory_id, f"2026-12-0{index + 1}T00:00:00Z")

    first = ams.list_memories(SCOPE, page=1, page_size=2)
    second = ams.list_memories(SCOPE, page=2, page_size=2)
    third = ams.list_memories(SCOPE, page=3, page_size=2)

    assert first["total"] == 5 and first["page"] == 1 and first["page_size"] == 2
    assert [item["id"] for item in first["items"]] == [ids[4], ids[3]]
    assert [item["id"] for item in second["items"]] == [ids[2], ids[1]]
    assert [item["id"] for item in third["items"]] == [ids[0]]
    assert third["total"] == 5
    # 返回给桥接层的字典必须能直接 JSON 序列化
    json.dumps(first)

    clamped = ams.list_memories(SCOPE, page=1, page_size=1000)
    assert clamped["page_size"] == 100
    assert ams.list_memories(SCOPE, page=1, page_size=0)["page_size"] == 1


def test_list_memories_filters_query_and_created_range(ams):
    normal_id = ams.add_fact("Apollo 项目代号", SCOPE).ids[0]
    manual_id = ams.add_fact("用户偏好简洁回答", SCOPE, source="manual").ids[0]
    lesson_id = ams.memories.insert_lesson(
        scope=SCOPE,
        text="部署前先看 diff",
        text_lemmatized=lemmatize("部署前先看 diff"),
        data_hash=memory_hash("部署前先看 diff"),
        vector=[1.0, 0.0, 0.0, 0.0],
        lesson_kind="pitfall",
        task_type="deployment",
        severity="high",
        outcome="failure",
    )
    assert lesson_id is not None

    assert {item["id"] for item in ams.list_memories(SCOPE, memory_type="lesson")["items"]} == {
        lesson_id
    }
    assert ams.list_memories(SCOPE, memory_type="atomic_fact")["total"] == 2
    # 插件 UI 的类型值写作 procedural，AMS 列值是 procedural_memory：输入别名要接受
    assert ams.list_memories(SCOPE, memory_type="procedural")["total"] == 0
    assert {
        item["id"] for item in ams.list_memories(SCOPE, source="user_manual")["items"]
    } == {manual_id}
    assert ams.list_memories(SCOPE, source="auto_extracted")["total"] == 2
    assert [item["id"] for item in ams.list_memories(SCOPE, query="apollo")["items"]] == [
        normal_id
    ]

    set_created_at(ams, normal_id, "2026-12-01T00:00:00Z")
    set_created_at(ams, manual_id, "2026-12-02T00:00:00Z")
    set_created_at(ams, lesson_id, "2026-12-03T00:00:00Z")
    window = ams.list_memories(
        SCOPE,
        created_after="2026-12-01T00:00:00Z",
        created_before="2026-12-03T00:00:00Z",
    )
    assert {item["id"] for item in window["items"]} == {normal_id, manual_id}


def test_list_memories_status_is_computed_with_precedence(ams):
    normal_id = ams.add_fact("普通记忆", SCOPE).ids[0]
    expired_id = ams.add_fact("过期记忆", SCOPE).ids[0]
    ams.set_memory_expiry(expired_id, SCOPE, "2020-01-01T00:00:00Z")
    superseded_id = ams.add_fact("旧结论", SCOPE).ids[0]
    successor_id = ams.add_fact("新结论", SCOPE).ids[0]
    ams.supersede_memory(superseded_id, SCOPE, by_memory_id=successor_id)
    forgotten_id = ams.add_fact("已遗忘记忆", SCOPE).ids[0]
    ams.forget_memory(forgotten_id, SCOPE)

    statuses = {
        item["id"]: item["status"] for item in ams.list_memories(SCOPE, page_size=100)["items"]
    }
    assert statuses[normal_id] == "normal"
    assert statuses[successor_id] == "normal"
    assert statuses[expired_id] == "expired"
    assert statuses[superseded_id] == "superseded"
    assert statuses[forgotten_id] == "forgotten"

    assert ams.list_memories(SCOPE, status="expired")["total"] == 1
    assert ams.list_memories(SCOPE, status="superseded")["total"] == 1
    assert ams.list_memories(SCOPE, status="forgotten")["total"] == 1
    assert ams.list_memories(SCOPE, status="normal")["total"] == 2

    # 状态筛选与列表里的计算口径必须一致
    for status in ("normal", "expired", "superseded", "forgotten"):
        items = ams.list_memories(SCOPE, status=status, page_size=100)["items"]
        assert all(item["status"] == status for item in items)

    with pytest.raises(SchemaValidationError):
        ams.list_memories(SCOPE, status="deleted")
    with pytest.raises(SchemaValidationError):
        ams.list_memories(SCOPE, source="user_typed")
    with pytest.raises(SchemaValidationError):
        ams.list_memories(SCOPE, memory_type="fact")


# ================================================================== 编辑


def test_update_memory_keeps_id_recomputes_hash_and_migrates_links(ams):
    memory_id = ams.add_fact("我对花生过敏", SCOPE, source="manual").ids[0]
    old_entity = ams.entities.get_by_name(SCOPE, "花生")
    assert old_entity is not None and memory_id in old_entity.linked_memory_ids

    result = ams.update_memory(memory_id, SCOPE, "我对坚果过敏")

    assert result["memory_id"] == memory_id
    assert result["entity_link_status"] == "linked"
    record = ams.get_memory(memory_id)
    assert record is not None
    assert record.data == "我对坚果过敏"
    assert record.data_hash == memory_hash("我对坚果过敏")
    assert record.source == "manual"  # 编辑不得改写 source
    assert record.updated_at == result["updated_at"]

    refreshed_old = ams.entities.get_by_name(SCOPE, "花生")
    assert refreshed_old is not None
    assert memory_id not in refreshed_old.linked_memory_ids
    assert memory_id not in refreshed_old.forgotten_memory_ids

    new_entity = ams.entities.get_by_name(SCOPE, "坚果")
    assert new_entity is not None and memory_id in new_entity.linked_memory_ids

    item = next(
        item for item in ams.list_memories(SCOPE, page_size=100)["items"] if item["id"] == memory_id
    )
    assert item["updated_at"] == result["updated_at"]
    assert item["data"] == "我对坚果过敏"


def test_update_memory_rejects_duplicate_and_invalid_input(ams):
    first = ams.add_fact("用户喜欢茶", SCOPE).ids[0]
    second = ams.add_fact("用户喜欢咖啡", SCOPE).ids[0]
    assert second != first

    with pytest.raises(DuplicateMemoryError):
        ams.update_memory(first, SCOPE, "用户喜欢咖啡")

    with pytest.raises(SchemaValidationError):
        ams.update_memory(first, SCOPE, "   ")
    with pytest.raises(SchemaValidationError):
        ams.update_memory(first, SCOPE, "x" * 1001)
    with pytest.raises(SchemaValidationError):
        ams.update_memory("mem_missing", SCOPE, "任何文本")
    with pytest.raises(InvalidScopeError):
        ams.update_memory(first, Scope(tenant_id="t2"), "用户喜欢茶")

    # 改成自己原来的文本不算重复
    same = ams.update_memory(first, SCOPE, "用户喜欢茶")
    assert same["memory_id"] == first
    assert ams.get_memory(first).data_hash == memory_hash("用户喜欢茶")


# ================================================================== 图谱


def test_export_graph_edge_weight_from_shared_memories(ams):
    memory_ids = [ams.add_fact(f"花生过敏记录 {index}", SCOPE).ids[0] for index in range(3)]

    graph = ams.export_graph(SCOPE)

    assert graph["truncated"] is False
    nodes = {node["canonical_name"]: node for node in graph["nodes"]}
    assert set(nodes) == {"花生", "过敏"}
    assert nodes["花生"]["mention_count"] == 3
    assert len(nodes["花生"]["memory_ids"]) == 3
    assert set(nodes["花生"]["memory_ids"]) == set(memory_ids)
    json.dumps(graph)

    assert len(graph["edges"]) == 1
    edge = graph["edges"][0]
    assert edge["weight"] == 3
    assert set(edge["shared_memory_ids"]) == set(memory_ids)
    assert {edge["source_id"], edge["target_id"]} == {
        nodes["花生"]["id"],
        nodes["过敏"]["id"],
    }

    assert ams.export_graph(SCOPE, min_edge_weight=4)["edges"] == []


def test_export_graph_caps_nodes_at_200_and_reports_truncated(ams):
    for index in range(205):
        ams.entities.create(
            SCOPE, f"实体{index}", "other", [1.0, 0.0, 0.0, 0.0], f"mem_missing_{index}"
        )

    graph = ams.export_graph(SCOPE, max_nodes=500)

    assert len(graph["nodes"]) == 200
    assert graph["truncated"] is True
    # 链接指向不存在的记忆：必须被丢掉，不能出现悬空 memory id
    assert all(node["memory_ids"] == [] for node in graph["nodes"])

    single = ams.export_graph(SCOPE, max_nodes=1)
    assert len(single["nodes"]) == 1 and single["truncated"] is True


# ================================================================== 导出


def test_export_snapshot_includes_vectors_rules_skills_and_safe_config(ams):
    ams.add_fact("我对花生过敏", SCOPE)
    write_rule(ams)
    write_skill(ams)

    raw = ams.export_snapshot(SCOPE)
    assert isinstance(raw, bytes)
    snapshot = json.loads(raw)

    assert snapshot["schema_version"] == "1.0"
    assert snapshot["scope"] == SCOPE.as_dict()
    assert snapshot["embedding_model"] == ams.config.embedding_model
    assert snapshot["embedding_dim"] == DIM
    assert isinstance(snapshot["exported_at"], str)

    assert snapshot["memories"] and snapshot["entities"]
    assert all("vector" in item for item in snapshot["memories"])
    assert all("vector" in item for item in snapshot["entities"])
    assert all(isinstance(value, float) for value in snapshot["memories"][0]["vector"])

    assert snapshot["rules"][0]["path"] == "rules/incident-priority.md"
    assert "先看最近部署" in snapshot["rules"][0]["content"]
    assert snapshot["skills"][0]["path"] == "skills/deploy-k8s-app/SKILL.md"
    assert snapshot["skills"][0]["consistency"]["source_hash"] == "abc"

    config_snapshot = snapshot["config_snapshot"]
    assert "side_llm_endpoint" not in config_snapshot
    assert "query_llm_endpoint" not in config_snapshot
    assert "session_llm_endpoint" not in config_snapshot
    assert config_snapshot["embedding_dim"] == DIM
    serialized = json.dumps(snapshot, ensure_ascii=False)
    assert "http://side.local" not in serialized
    assert "api_key" not in serialized.lower()

    compact = json.loads(ams.export_snapshot(SCOPE, include_vectors=False))
    assert all("vector" not in item for item in compact["memories"])
    assert all("vector" not in item for item in compact["entities"])


def test_export_snapshot_is_scope_exact(ams):
    mine = ams.add_fact("本用户的记忆", SCOPE).ids[0]
    ams.add_fact("别人的记忆", OTHER_SCOPE)

    snapshot = json.loads(ams.export_snapshot(SCOPE))
    assert [item["id"] for item in snapshot["memories"]] == [mine]


# ================================================================== 导入


def test_import_merge_dedupes_by_hash_and_reports_progress(ams):
    first = ams.add_fact("我对花生过敏", SCOPE).ids[0]
    second = ams.add_fact("我的项目代号是 Apollo", SCOPE).ids[0]
    snapshot = ams.export_snapshot(SCOPE)

    ams.purge_memory(first, SCOPE, confirm=True)
    events: list[dict] = []
    report = ams.import_snapshot(
        snapshot, SCOPE, mode="merge", on_progress=events.append
    )

    assert report == {
        "imported": 1,
        "skipped_duplicate": 1,
        "failed": 0,
        "duration_ms": report["duration_ms"],
        "mode": "merge",
    }
    assert isinstance(report["duration_ms"], int) and report["duration_ms"] >= 0
    assert ams.list_memories(SCOPE, page_size=100)["total"] == 2
    assert ams.get_memory(first) is not None and ams.get_memory(second) is not None

    entity = ams.entities.get_by_name(SCOPE, "花生")
    assert entity is not None
    assert first in entity.linked_memory_ids  # 实体链接从快照 payload 重建
    assert second not in entity.linked_memory_ids

    assert events and all(set(event) == {"phase", "done", "total"} for event in events)
    assert events[-1]["phase"] == "done"
    json.dumps(report)  # 报告不含回调，直接可序列化

    again = ams.import_snapshot(snapshot, SCOPE, mode="merge")
    assert again["imported"] == 0 and again["skipped_duplicate"] == 2


def test_import_replace_requires_confirm_and_only_touches_target_scope(ams):
    mine = ams.add_fact("我的记忆", SCOPE).ids[0]
    other = ams.add_fact("别人的记忆", OTHER_SCOPE).ids[0]
    snapshot = ams.export_snapshot(SCOPE)

    with pytest.raises(ApprovalRequiredError):
        ams.import_snapshot(snapshot, SCOPE, mode="replace")
    assert ams.get_memory(mine) is not None  # 拒绝必须是"什么都没做"
    assert ams.list_memories(SCOPE, page_size=100)["total"] == 1

    report = ams.import_snapshot(snapshot, SCOPE, mode="replace", confirm=True)
    assert report["imported"] == 1 and report["failed"] == 0
    assert ams.get_memory(mine) is not None
    assert ams.get_memory(other) is not None  # 别的用户一行不动
    assert ams.list_memories(OTHER_SCOPE)["total"] == 1


def test_import_merge_links_into_existing_same_name_entity(tmp_path):
    """import 到已有库：快照实体 ID 对不上时按 canonical_name 合并，不能丢链接。"""
    source = Ams(make_config(tmp_path / "source"), FakeLLM(), FakeEmbeddings(embed_table()))
    try:
        source.add_fact("我对花生过敏", SCOPE)
        snapshot = source.export_snapshot(SCOPE)
        snapshot_memory_id = json.loads(snapshot)["memories"][0]["id"]
    finally:
        source.close()

    target = Ams(make_config(tmp_path / "target"), FakeLLM(), FakeEmbeddings(embed_table()))
    try:
        existing_memory = target.add_fact("花生相关记录", SCOPE).ids[0]
        existing_entity = target.entities.get_by_name(SCOPE, "花生")
        assert existing_entity is not None

        report = target.import_snapshot(snapshot, SCOPE, mode="merge")

        assert report["imported"] == 1 and report["failed"] == 0
        refreshed = target.entities.get_by_name(SCOPE, "花生")
        assert refreshed is not None and refreshed.id == existing_entity.id
        assert set(refreshed.linked_memory_ids) == {existing_memory, snapshot_memory_id}
    finally:
        target.close()


def test_import_rejects_scope_mismatch_and_bad_schema(ams):
    ams.add_fact("我的记忆", SCOPE)
    snapshot = ams.export_snapshot(SCOPE)

    with pytest.raises(InvalidScopeError):
        ams.import_snapshot(snapshot, OTHER_SCOPE, mode="merge")

    payload = json.loads(snapshot)
    payload["schema_version"] = "2.0"
    with pytest.raises(SchemaValidationError):
        ams.import_snapshot(
            json.dumps(payload).encode("utf-8"), SCOPE, mode="merge"
        )

    with pytest.raises(SchemaValidationError):
        ams.import_snapshot(snapshot, SCOPE, mode="overwrite")

    with pytest.raises(SchemaValidationError):
        ams.import_snapshot("不是字节", SCOPE, mode="merge")


def test_import_rejects_snapshot_above_size_limit(ams, monkeypatch):
    import ams.management as management

    monkeypatch.setattr(management, "MAX_SNAPSHOT_BYTES", 10)
    with pytest.raises(SchemaValidationError):
        ams.import_snapshot(b"x" * 11, SCOPE, mode="merge")


def test_snapshot_round_trip_counts_match(tmp_path):
    """导出 → 在全新库 replace 导入：记忆数、实体数、实体链接数完全一致。"""
    source = Ams(make_config(tmp_path / "source"), FakeLLM(), FakeEmbeddings(embed_table()))
    try:
        for index in range(3):
            source.add_fact(f"花生过敏记录 {index}", SCOPE)
        write_rule(source)
        write_skill(source)
        snapshot = source.export_snapshot(SCOPE)
        source_graph = source.export_graph(SCOPE)
        source_list = source.list_memories(SCOPE, page_size=100)
    finally:
        source.close()

    target = Ams(make_config(tmp_path / "target"), FakeLLM(), FakeEmbeddings(embed_table()))
    try:
        report = target.import_snapshot(snapshot, SCOPE, mode="replace", confirm=True)
        assert report["imported"] == 3 and report["failed"] == 0

        target_list = target.list_memories(SCOPE, page_size=100)
        assert target_list["total"] == source_list["total"] == 3
        assert {item["data"] for item in target_list["items"]} == {
            item["data"] for item in source_list["items"]
        }

        target_graph = target.export_graph(SCOPE)
        assert len(target_graph["nodes"]) == len(source_graph["nodes"])
        assert {
            (node["canonical_name"], node["mention_count"]) for node in target_graph["nodes"]
        } == {
            (node["canonical_name"], node["mention_count"]) for node in source_graph["nodes"]
        }
        assert [edge["weight"] for edge in target_graph["edges"]] == [
            edge["weight"] for edge in source_graph["edges"]
        ]
        assert [set(edge["shared_memory_ids"]) for edge in target_graph["edges"]] == [
            set(edge["shared_memory_ids"]) for edge in source_graph["edges"]
        ]
    finally:
        target.close()


def test_snapshot_round_trip_keeps_lesson_and_procedural_payload(tmp_path):
    source = Ams(make_config(tmp_path / "source"), FakeLLM(), FakeEmbeddings(embed_table()))
    try:
        lesson_id = source.memories.insert_lesson(
            scope=SCOPE,
            text="部署前先看 diff",
            text_lemmatized=lemmatize("部署前先看 diff"),
            data_hash=memory_hash("部署前先看 diff"),
            vector=[1.0, 0.0, 0.0, 0.0],
            lesson_kind="pitfall",
            task_type="deployment",
            severity="high",
            outcome="failure",
            source="manual",
        )
        procedural_id = source.memories.insert_procedural(
            scope=SCOPE,
            data="部署应用到 K8s",
            text_lemmatized=lemmatize("部署应用到 K8s"),
            data_hash=memory_hash("部署应用到 K8s"),
            vector=[0.0, 1.0, 0.0, 0.0],
            task_type="deployment",
            steps=[{"action": "构建镜像", "command": "docker build -t app ."}],
            tags=["kubernetes"],
            outcome="success",
        )
        assert lesson_id is not None and procedural_id is not None
        snapshot = source.export_snapshot(SCOPE)
    finally:
        source.close()

    target = Ams(make_config(tmp_path / "target"), FakeLLM(), FakeEmbeddings(embed_table()))
    try:
        report = target.import_snapshot(snapshot, SCOPE, mode="replace", confirm=True)
        assert report["imported"] == 2 and report["failed"] == 0

        lesson = target.db.query_one("SELECT * FROM memories WHERE id = ?", (lesson_id,))
        assert lesson is not None
        assert lesson["lesson_kind"] == "pitfall" and lesson["severity"] == "high"
        assert lesson["outcome"] == "failure" and lesson["source"] == "manual"
        assert lesson["task_type"] == "deployment"

        procedural = target.db.query_one(
            "SELECT * FROM memories WHERE id = ?", (procedural_id,)
        )
        assert procedural is not None
        assert procedural["memory_type"] == "procedural_memory"
        assert json.loads(procedural["steps_json"]) == [
            {"action": "构建镜像", "command": "docker build -t app ."}
        ]
        assert procedural["entity_link_status"] == "skipped"
        assert target.list_memories(SCOPE, memory_type="procedural")["total"] == 1
        assert target.list_memories(SCOPE, memory_type="procedural_memory")["total"] == 1
    finally:
        target.close()


def test_replace_round_trip_into_same_database_restores_links(ams):
    memory_ids = [ams.add_fact(f"花生过敏记录 {index}", SCOPE).ids[0] for index in range(3)]
    snapshot = ams.export_snapshot(SCOPE)
    entity_before = ams.entities.get_by_name(SCOPE, "花生")
    assert entity_before is not None and set(entity_before.linked_memory_ids) == set(memory_ids)

    report = ams.import_snapshot(snapshot, SCOPE, mode="replace", confirm=True)

    assert report["imported"] == 3
    assert ams.list_memories(SCOPE, page_size=100)["total"] == 3
    entity_after = ams.entities.get_by_name(SCOPE, "花生")
    assert entity_after is not None
    assert set(entity_after.linked_memory_ids) == set(memory_ids)
    assert entity_after.mention_count == 3
