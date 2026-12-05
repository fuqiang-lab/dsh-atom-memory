"""§5.3 固化 + 审批门禁测试：触发条件、正文契约、双分支落盘、状态机四态。"""

from __future__ import annotations

import json

import pytest

from ams.config import Config
from ams.errors import (
    ApprovalNotFoundError,
    ApprovalRequiredError,
    LLMUnavailableError,
    SchemaValidationError,
)
from ams.skills import (
    ApprovalStore,
    SkillDraft,
    SkillFields,
    SkillSolidifier,
    parse_body,
    parse_skill,
    render_skill,
)
from ams.skills.paths import global_skill_dir, pending_skill_dir, project_skill_dir
from ams.storage import Database
from ams.text import lemmatize

DIM = 4
EVAL_MARKER = "固化评估器"
DRAFT_MARKER = "SKILL.md 生成器"


def draft_payload(**overrides):
    payload = {
        "name": "deploy-k8s-app",
        "description": "Deploy a containerized app to Kubernetes",
        "steps": [
            "Build image: `docker build -t app:latest .`",
            "Apply manifest: `kubectl apply -f k8s/`",
            "Verify rollout: `kubectl rollout status deployment/app`",
        ],
        "notes": ["Apply 后用 kubectl get pods 确认"],
        "tags": ["kubernetes", "deployment"],
    }
    payload.update(overrides)
    return payload


class RoutedLLM:
    def __init__(self, *, eval_result=None, draft=None, eval_error=None, draft_error=None):
        self.eval_result = {"ready": True, "reasons": []} if eval_result is None else eval_result
        self.draft = draft_payload() if draft is None else draft
        self.eval_error = eval_error
        self.draft_error = draft_error
        self.calls: list[str] = []

    def complete_json(self, *, system: str, user: str, timeout_ms: int):
        if EVAL_MARKER in system:
            self.calls.append("eval")
            if self.eval_error:
                raise self.eval_error
            return self.eval_result
        if DRAFT_MARKER in system:
            self.calls.append("draft")
            if self.draft_error:
                raise self.draft_error
            return self.draft
        raise AssertionError(f"未知提示词：{system[:40]}")


class RecordingCallback:
    def __init__(self, *, error=None):
        self.requests = []
        self.error = error

    def request_approval(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error


def make_config(tmp_path, **overrides) -> Config:
    base = dict(
        db_path=str(tmp_path / "ams.sqlite3"),
        embedding_dim=DIM,
        side_llm_endpoint="http://side.local/v1",
        side_llm_model="side",
        agents_home=str(tmp_path / ".agents"),
        solidification_threshold=3,
        success_rate_threshold=0.8,
        approval_timeout_days=7,
    )
    base.update(overrides)
    return Config(**base)


@pytest.fixture()
def config(tmp_path) -> Config:
    return make_config(tmp_path)


@pytest.fixture()
def db(config):
    database = Database(config).open()
    yield database
    database.close()


def add_procedure(db, config, *, memory_id="proc_01", hit_count=5, success_count=5, solidified=0, steps=None):
    db.write(
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id, "
        "user_id, project_id, attributed_to, task_type, steps_json, hit_count, success_count, "
        "solidified, created_at) VALUES (?, 'procedural_memory', ?, ?, ?, 't1', '', '', 'agent', "
        "'deployment', ?, ?, ?, ?, '2026-12-05T10:00:00Z')",
        (
            memory_id,
            "部署 K8s 应用的流程",
            f"hash_{memory_id}",
            lemmatize("部署 K8s 应用的流程"),
            json.dumps(steps or [{"order": 1, "action": "build", "command": "docker build -t app ."}], ensure_ascii=False),
            hit_count,
            success_count,
            solidified,
        ),
    )
    return memory_id


def build(db, config, llm=None, callback=None):
    return SkillSolidifier(db, config, llm or RoutedLLM(), callback=callback)


# ------------------------------------------------------------------ 触发条件

def test_below_hit_threshold_is_skipped(db, config):
    add_procedure(db, config, hit_count=2)
    outcome = build(db, config).solidify_procedural("proc_01", _scope())
    assert outcome.status == "skipped"
    assert "hit_count_below_threshold" in outcome.reason


def test_below_success_rate_is_skipped(db, config):
    add_procedure(db, config, hit_count=5, success_count=2)
    outcome = build(db, config).solidify_procedural("proc_01", _scope())
    assert outcome.status == "skipped"
    assert "success_rate_below_threshold" in outcome.reason


def test_already_solidified_is_skipped(db, config):
    add_procedure(db, config, solidified=1)
    outcome = build(db, config).solidify_procedural("proc_01", _scope())
    assert outcome.reason == "already_solidified"


def test_non_procedural_memory_is_rejected(db, config):
    db.write(
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id, "
        "attributed_to, created_at) VALUES ('mem_1', 'atomic_fact', 'x', 'h', 'x', 't1', 'user', '2026-12-05T10:00:00Z')"
    )
    with pytest.raises(SchemaValidationError):
        build(db, config).solidify_procedural("mem_1", _scope())


def test_evaluation_rejection_is_reported(db, config):
    add_procedure(db, config)
    llm = RoutedLLM(eval_result={"ready": False, "reasons": ["第 3 步缺少回退方案"]})
    outcome = build(db, config, llm).solidify_procedural("proc_01", _scope())
    assert outcome.status == "skipped"
    assert "第 3 步缺少回退方案" in outcome.reason


def test_evaluation_failure_does_not_write_skill(db, config, tmp_path):
    add_procedure(db, config)
    llm = RoutedLLM(eval_error=LLMUnavailableError("side down"))
    outcome = build(db, config, llm).solidify_procedural("proc_01", _scope())
    assert outcome.status == "skipped"
    assert "evaluation_failed" in outcome.reason
    assert not pending_skill_dir(config, "deploy-k8s-app").exists()


# ------------------------------------------------------------------ 正文契约

def test_invalid_draft_name_is_rejected(db, config):
    add_procedure(db, config)
    llm = RoutedLLM(draft=draft_payload(name="Deploy_K8s"))
    outcome = build(db, config, llm).solidify_procedural("proc_01", _scope())
    assert outcome.status == "skipped"
    assert "draft_failed" in outcome.reason


def test_draft_without_steps_is_rejected(db, config):
    add_procedure(db, config)
    llm = RoutedLLM(draft=draft_payload(steps=[]))
    outcome = build(db, config, llm).solidify_procedural("proc_01", _scope())
    assert outcome.status == "skipped"


def test_body_contract_requires_notes_heading():
    with pytest.raises(SchemaValidationError):
        parse_body("## Steps\n\n1. a\n")
    with pytest.raises(SchemaValidationError):
        parse_body("## Steps\n\n1. a\n\n3. c\n\n## Notes\n")
    parsed = parse_body("## Steps\n\n1. a\n2. b\n\n## Notes\n\n- n\n")
    assert parsed.steps == ("a", "b") and parsed.notes == ("n",)


# ------------------------------------------------------------------ 项目级

def test_project_scope_writes_active_skill_directly(db, config, tmp_path):
    add_procedure(db, config)
    project = tmp_path / "Apollo"
    project.mkdir()

    outcome = build(db, config).solidify_procedural(
        "proc_01", _scope(project_id="Apollo"), project_root=project
    )

    assert outcome.status == "active"
    path = project_skill_dir(project, "deploy-k8s-app") / "SKILL.md"
    assert path.is_file()
    document = parse_skill(path.read_text(encoding="utf-8"))
    assert document.fields.status == "active"
    assert document.fields.scope_level == "project"
    assert document.fields.approved_by is None
    assert document.fields.source_memory_ids == ("proc_01",)
    assert db.scalar("SELECT solidified FROM memories WHERE id = 'proc_01'") == 1


# ------------------------------------------------------------------ 全局审批

def test_global_scope_enters_pending_with_callback(db, config):
    add_procedure(db, config)
    callback = RecordingCallback()

    outcome = build(db, config, callback=callback).solidify_procedural("proc_01", _scope())

    assert outcome.status == "pending"
    assert outcome.approval_id is not None
    directory = pending_skill_dir(config, "deploy-k8s-app")
    assert (directory / "SKILL.md").is_file()
    request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
    assert request["status"] == "pending"
    assert request["skill_name"] == "deploy-k8s-app"
    assert request["source_memory_ids"] == ["proc_01"]
    assert request["trigger_reason"] == "hit_count=5, success_rate=1.00"
    assert len(request["steps_preview"]) == 3
    # 未批准前不得标记固化
    assert db.scalar("SELECT solidified FROM memories WHERE id = 'proc_01'") == 0
    assert len(callback.requests) == 1
    assert callback.requests[0].approval_id == outcome.approval_id


def test_pending_draft_generation_defers_memory_solidified_flag(db, config):
    add_procedure(db, config)
    build(db, config).solidify_procedural("proc_01", _scope())
    document = parse_skill((pending_skill_dir(config, "deploy-k8s-app") / "SKILL.md").read_text(encoding="utf-8"))
    assert document.fields.status == "pending_approval"
    assert document.fields.scope_level == "global"


def test_same_name_pending_draft_is_reused(db, config):
    add_procedure(db, config)
    solidifier = build(db, config)

    first = solidifier.solidify_procedural("proc_01", _scope())
    second = solidifier.solidify_procedural("proc_01", _scope())

    assert first.approval_id == second.approval_id
    assert second.reused_draft is True
    assert len(ApprovalStore(config, db).list_pending()) == 1


def test_callback_failure_keeps_draft(db, config):
    add_procedure(db, config)
    outcome = build(db, config, callback=RecordingCallback(error=RuntimeError("runtime down"))).solidify_procedural(
        "proc_01", _scope()
    )
    assert outcome.status == "pending"
    assert "callback_failed" in (outcome.reason or "")
    assert (pending_skill_dir(config, "deploy-k8s-app") / "request.json").is_file()


# ------------------------------------------------------------------ 状态机

def approve_flow(db, config):
    add_procedure(db, config)
    outcome = build(db, config).solidify_procedural("proc_01", _scope())
    return outcome.approval_id


def test_approve_moves_draft_to_global_dir(db, config):
    add_procedure(db, config)
    approval_id = build(db, config).solidify_procedural("proc_01", _scope()).approval_id
    store = ApprovalStore(config, db)

    request = store.resolve(approval_id, "approved")

    assert request.status == "approved"
    target = global_skill_dir(config, "deploy-k8s-app") / "SKILL.md"
    assert target.is_file()
    document = parse_skill(target.read_text(encoding="utf-8"))
    assert document.fields.status == "active"
    assert document.fields.scope_level == "global"
    assert document.fields.approved_by == "user"
    assert document.fields.approved_at
    assert not pending_skill_dir(config, "deploy-k8s-app").exists()


def test_approve_marks_source_memory_solidified(db, config):
    add_procedure(db, config)
    solidifier = build(db, config)
    approval_id = solidifier.solidify_procedural("proc_01", _scope()).approval_id
    assert db.scalar("SELECT solidified FROM memories WHERE id = 'proc_01'") == 0

    solidifier.resolve_approval(approval_id, "approved")

    assert db.scalar("SELECT solidified FROM memories WHERE id = 'proc_01'") == 1


def test_reject_keeps_draft_and_records_reason(db, config):
    add_procedure(db, config)
    approval_id = build(db, config).solidify_procedural("proc_01", _scope()).approval_id
    store = ApprovalStore(config, db)

    request = store.resolve(approval_id, "rejected", "步骤太具体，不适合全局")

    assert request.status == "rejected"
    assert request.rejection_reason == "步骤太具体，不适合全局"
    draft = pending_skill_dir(config, "deploy-k8s-app") / "SKILL.md"
    assert draft.is_file()
    on_disk = json.loads((pending_skill_dir(config, "deploy-k8s-app") / "request.json").read_text(encoding="utf-8"))
    assert on_disk["status"] == "rejected"
    assert on_disk["rejection_reason"] == "步骤太具体，不适合全局"


def test_reject_requires_reason(db, config):
    approval_id = approve_flow(db, config)
    with pytest.raises(SchemaValidationError):
        ApprovalStore(config, db).resolve(approval_id, "rejected")


def test_timeout_is_not_rejected(db, config):
    approval_id = approve_flow(db, config)
    store = ApprovalStore(config, db)

    expired = store.expire(force=True)

    assert [request.approval_id for request in expired] == [approval_id]
    on_disk = json.loads((pending_skill_dir(config, "deploy-k8s-app") / "request.json").read_text(encoding="utf-8"))
    assert on_disk["status"] == "timeout"
    assert on_disk["rejection_reason"] is None
    assert store.list_pending() == []


def test_resolve_unknown_approval_raises(config, db):
    with pytest.raises(ApprovalNotFoundError):
        ApprovalStore(config, db).resolve("apr_missing", "approved")


def test_double_resolve_is_rejected(db, config):
    approval_id = approve_flow(db, config)
    store = ApprovalStore(config, db)
    store.resolve(approval_id, "approved")
    with pytest.raises(SchemaValidationError):
        store.resolve(approval_id, "approved")


def test_check_approval_returns_current_status(db, config):
    approval_id = approve_flow(db, config)
    store = ApprovalStore(config, db)
    assert store.check(approval_id).status == "pending"
    store.resolve(approval_id, "approved")
    assert store.check(approval_id).status == "approved"


# ------------------------------------------------------------------ 审批门禁

def test_global_render_without_approved_by_is_blocked():
    draft = SkillDraft(
        name="deploy-k8s-app",
        description="x",
        steps=("a",),
        scope_level="global",
    )
    fields = SkillFields(
        name="deploy-k8s-app",
        description="x",
        version="1.0.0",
        status="active",
        scope_level="global",
    )
    with pytest.raises(ApprovalRequiredError):
        render_skill(draft, fields)


def test_project_render_does_not_require_approved_by():
    draft = SkillDraft(
        name="deploy-k8s-app", description="x", steps=("a",), scope_level="project"
    )
    fields = SkillFields(
        name="deploy-k8s-app",
        description="x",
        version="1.0.0",
        status="active",
        scope_level="project",
    )
    assert "status: active" in render_skill(draft, fields)


def _scope(**overrides):
    from ams.scope import Scope

    base = dict(tenant_id="t1", agent_id="ops_agent")
    base.update(overrides)
    return Scope(**base)
