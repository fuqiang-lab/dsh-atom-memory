"""§8 注入 + §10 门面 + §10.5 实体维护的端到端测试。"""

from __future__ import annotations

import json
from datetime import timedelta

import pytest

from ams.clock import utc_now
from ams.config import Config
from ams.errors import ApprovalNotFoundError, SchemaValidationError
from ams.injection import as_messages, build_injection, injected_memory_ids
from ams.lessons import TaskContext, ToolCall
from ams.rules import rules_dir_for
from ams.scope import Scope
from ams.service import Ams
from ams.skills import parse_skill
from ams.skills.paths import global_skill_dir, project_skill_dir

DIM = 4
FACT_MARKER = "原子事实抽取器"
ENTITY_MARKER = "实体抽取器"
LESSON_MARKER = "经验教训抽取器"
PROC_MARKER = "程序性记忆抽取器"
EVAL_MARKER = "固化评估器"
DRAFT_MARKER = "SKILL.md 生成器"


class FakeEmbeddings:
    dim = DIM

    def __init__(self, table=None):
        self.table = table or {}

    def embed(self, texts):
        return [list(self.table.get(text, [1.0, 0.0, 0.0, 0.0])) for text in texts]


class FakeLLM:
    """一个可路由的旁路 LLM，按提示词返回不同结构。"""

    def __init__(self):
        self.calls: list[str] = []

    def complete_json(self, *, system: str, user: str, timeout_ms: int):
        if FACT_MARKER in system:
            self.calls.append("fact")
            return {"facts": ["用户对花生过敏"]}
        if ENTITY_MARKER in system:
            self.calls.append("entity")
            return {"entities": [{"name": "花生", "type": "product"}]}
        if LESSON_MARKER in system:
            self.calls.append("lesson")
            return {
                "title": "排查生产故障的优先级",
                "action": "先检查日志",
                "result": "花了 30 分钟",
                "reason": "问题出在配置",
                "improvement": "先看最近部署",
                "task_type": "incident_response",
                "lesson_kind": "pitfall",
                "severity": "high",
                "outcome": "failure",
                "tags": ["deployment"],
                "reuse_scope": "global",
            }
        if PROC_MARKER in system:
            self.calls.append("procedural")
            return {
                "description": "部署应用到 K8s",
                "task_type": "deployment",
                "steps": [{"action": "构建镜像", "command": "docker build -t app ."}],
                "tags": ["kubernetes"],
            }
        if EVAL_MARKER in system:
            self.calls.append("eval")
            return {"ready": True, "reasons": []}
        if DRAFT_MARKER in system:
            self.calls.append("draft")
            return {
                "name": "deploy-k8s-app",
                "description": "部署容器化应用到 Kubernetes",
                "steps": ["构建镜像", "应用清单"],
                "notes": [],
                "tags": ["kubernetes"],
            }
        raise AssertionError(f"未知提示词：{system[:30]}")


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
    service = Ams(config, FakeLLM(), FakeEmbeddings())
    yield service
    service.close()


SCOPE = Scope(tenant_id="t1", user_id="u1")


def write_rule(project, rule_id="incident-priority", severity="high", tags="故障"):
    directory = rules_dir_for(project)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{rule_id}.md").write_text(
        f"---\nrule_id: {rule_id}\ntask_type: incident_response\nseverity: {severity}\n"
        f"tags: [{tags}]\n---\n\n# 教训\n\n- 先看最近部署\n",
        encoding="utf-8",
    )


# ------------------------------------------------------------------ 写入 → 检索 → 注入

def test_add_fact_then_search_and_inject(ams, tmp_path):
    project = tmp_path / "Apollo"
    write_rule(project)
    written = ams.add_fact("我花生过敏", SCOPE)
    assert len(written.ids) == 1

    result = ams.search("花生 过敏", SCOPE, project_root=project)
    assert written.ids[0] in [hit.memory_id for hit in result.memories]

    block = ams.inject("花生 过敏", SCOPE, project_root=project)
    assert written.ids[0] in injected_memory_ids(block)
    text = block.render()
    assert "仅供引用" in text  # role=system 的注意力提示


def test_lesson_then_inject_contains_rule_and_memory(ams, tmp_path):
    project = tmp_path / "Apollo"
    write_rule(project)
    context = TaskContext(
        task_id="task_01",
        task_type="incident_response",
        description="排查线上 500",
        outcome="failure",
        trace=(ToolCall(name="run_command", arguments={"cmd": "tail app.log"}),),
    )

    ams.add_lesson(context, SCOPE)
    block = ams.inject("排查 故障", SCOPE, project_root=project)

    kinds = {entry.kind for entry in block.entries}
    assert "rule" in kinds and "memory" in kinds
    messages = as_messages(block)
    assert messages[0]["role"] == "system"


def test_injection_is_empty_for_blank_query(ams):
    block = ams.inject("   ", SCOPE)
    assert block.entries == ()
    assert as_messages(block) == []


def test_injection_truncates_long_entries(ams):
    ams.add_fact("x", SCOPE)
    for _ in range(3):
        ams.add_fact("用户对花生过敏", SCOPE)
    result = ams.search("花生", SCOPE)
    block = build_injection(result, ams.config, max_entry_chars=4)
    assert any(entry.truncated for entry in block.entries)


# ------------------------------------------------------------------ 异步写入

def test_background_write_is_processed_by_worker(ams):
    receipt = ams.add_fact("我花生过敏", SCOPE, background=True)
    assert receipt.task_id is not None and receipt.ids == ()
    assert ams.queue_depth() == {"queued": 1}

    outcomes = ams.process_tasks()

    assert [outcome.ok for outcome in outcomes] == [True]
    assert ams.queue_depth() == {}
    assert ams.db.scalar("SELECT count(*) FROM memories") == 1


def test_replay_tasks_after_interruption(ams):
    ams.add_fact("我花生过敏", SCOPE, background=True)
    ams.queue.claim()
    assert ams.replay_tasks() == 1
    assert ams.process_tasks()[0].ok is True


# ------------------------------------------------------------------ 审批链路

def test_solidification_approval_roundtrip(ams):
    memory_id = ams.add_procedural(
        [ToolCall(name="run_command", arguments={"cmd": "docker build ."})], SCOPE
    ).ids[0]
    for _ in range(3):
        assert ams.record_procedural_outcome(memory_id, True) is True

    outcome = ams.solidify_procedural(memory_id, SCOPE)
    assert outcome.status == "pending"

    pending = ams.list_pending_approvals()
    assert [request.approval_id for request in pending] == [outcome.approval_id]

    request = ams.resolve_approval(outcome.approval_id, "approved")
    assert request.status == "approved"
    assert ams.check_approval(outcome.approval_id).status == "approved"
    assert ams.list_pending_approvals() == []
    assert ams.db.scalar("SELECT solidified FROM memories WHERE id = ?", (memory_id,)) == 1

    path = global_skill_dir(ams.config, "deploy-k8s-app") / "SKILL.md"
    document = parse_skill(path.read_text(encoding="utf-8"))
    assert document.fields.status == "active" and document.fields.approved_by == "user"


def test_check_unknown_approval_raises(ams):
    with pytest.raises(ApprovalNotFoundError):
        ams.check_approval("apr_missing")


# ------------------------------------------------------------------ Skill 维护

def make_global_skill(ams):
    path = global_skill_dir(ams.config, "deploy-k8s-app") / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\nname: deploy-k8s-app\ndescription: 部署\ntask_type: deployment\n"
        "version: 1.0.0\nstatus: active\nscope_level: global\napproved_by: user\n"
        "approved_at: 2026-12-05T10:30:00Z\ntags: [kubernetes]\n"
        "source_memory_ids: []\ncreated_at: 2026-12-05\nupdated_at: 2026-12-05\n---\n\n"
        "## Steps\n\n1. 构建镜像\n2. 应用清单\n\n## Notes\n\n- 注意 rollout\n",
        encoding="utf-8",
    )
    return path


def test_verify_consistency_through_service(ams):
    make_global_skill(ams)
    reports = ams.verify_consistency()
    assert [report.skill_name for report in reports] == ["deploy-k8s-app"]


def test_verify_consistency_filters_by_name_and_scope(ams):
    make_global_skill(ams)
    assert ams.verify_consistency(skill_name="nope") == []
    assert len(ams.verify_consistency(skill_name="deploy-k8s-app", scope_level="global")) == 1
    assert ams.verify_consistency(scope_level="project") == []


def test_lifecycle_through_service(ams, tmp_path):
    project = tmp_path / "Apollo"
    path = project_skill_dir(project, "deploy-k8s-app") / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\nname: deploy-k8s-app\ndescription: 部署\ntask_type: deployment\n"
        "version: 1.0.0\nstatus: active\nscope_level: project\napproved_by: null\n"
        "tags: [kubernetes]\nsource_memory_ids: []\n---\n\n"
        "## Steps\n\n1. 构建镜像\n\n## Notes\n",
        encoding="utf-8",
    )

    assert ams.deprecate_skill("deploy-k8s-app", "project", "过时", project).action == "deprecated"
    assert ams.restore_skill("deploy-k8s-app", "project", project).action == "restored"
    assert ams.delete_skill("deploy-k8s-app", "project", confirm=True, project_root=project).action == "deleted"
    assert not path.exists()


def test_delete_without_confirm_is_rejected(ams):
    make_global_skill(ams)
    with pytest.raises(SchemaValidationError):
        ams.delete_skill("deploy-k8s-app", "global")


# ------------------------------------------------------------------ 实体维护

def test_cleanup_entity_links_removes_dangling(ams):
    memory_id = ams.add_fact("kubectl 排查故障", SCOPE).ids[0]
    entity = ams.entities.list_scoped(SCOPE)[0]
    ams.db.write(
        "UPDATE entities SET linked_memory_ids = json_insert(linked_memory_ids, '$[#]', 'mem_gone'), "
        "mention_count = mention_count + 1 WHERE id = ?",
        (entity.id,),
    )
    assert ams.cleanup_entity_links(entity.id) == 1
    refreshed = ams.entities.get(entity.id)
    assert refreshed.linked_memory_ids == (memory_id,)
    assert refreshed.mention_count == 1


def test_reindex_entity_recomputes_vector(ams):
    ams.add_fact("kubectl 排查故障", SCOPE)
    entity = ams.entities.list_scoped(SCOPE)[0]
    ams.db.write("UPDATE entities SET vector = NULL WHERE id = ?", (entity.id,))

    assert ams.reindex_entity(entity.id) is True
    row = ams.db.query_one("SELECT vector FROM entities WHERE id = ?", (entity.id,))
    assert row["vector"] is not None
    assert ams.reindex_entity("ent_missing") is False


# ------------------------------------------------------------------ 维护与配置

def test_run_maintenance_returns_summary(ams):
    make_global_skill(ams)
    summary = ams.run_maintenance()
    assert len(summary.consistency) == 1


def test_configure_returns_new_instance_sharing_db(ams):
    clone = ams.configure(top_n_semantic=7)
    assert clone.config.top_n_semantic == 7
    assert ams.config.top_n_semantic == 50
    assert clone.db is ams.db
    clone.close()
    assert ams.db.conn is not None  # 关闭 clone 不应断开共享连接


def test_purge_memory_cleans_links(ams):
    memory_id = ams.add_fact("kubectl 排查故障", SCOPE).ids[0]
    assert ams.get_memory(memory_id) is not None
    assert ams.purge_memory(memory_id, SCOPE, confirm=True).ok is True
    assert ams.get_memory(memory_id) is None
    entity = ams.entities.list_scoped(SCOPE)[0]
    assert entity.linked_memory_ids == ()


def test_drain_due_follows_configured_interval(config):
    """宿主循环按 config.task_drain_interval_s 判断是否该驱动队列（库内无定时器）。"""
    service = Ams(config, FakeLLM(), FakeEmbeddings())
    try:
        assert service.drain_due() is True  # 从未驱动过 → 立即到期

        service.process_tasks()
        assert service.drain_due() is False  # 刚驱动过 → 未到周期

        later = utc_now() + timedelta(seconds=config.task_drain_interval_s + 1)
        assert service.drain_due(now=later) is True
    finally:
        service.close()
