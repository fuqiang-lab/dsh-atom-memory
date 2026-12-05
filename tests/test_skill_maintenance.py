"""§6.3 更新维护 + §6.4 废弃/删除/恢复测试。"""

from __future__ import annotations

import json

import pytest

from ams import frontmatter
from ams.config import Config
from ams.errors import LLMUnavailableError, SchemaValidationError
from ams.skills import (
    SkillFields,
    SkillLifecycle,
    SkillUpdater,
    bump_version,
    render_body,
)
from ams.skills import parse_skill
from ams.skills.paths import global_skill_dir, pending_skill_dir, project_skill_dir
from ams.skills.pending import ApprovalStore
from ams.storage import Database

DIM = 4
UPDATE_MARKER = "Skill 更新器"


class FakeUpdateLLM:
    def __init__(self, *, steps=("构建镜像", "应用清单"), description=None, error=None, summary="改了第 2 步"):
        self.steps = steps
        self.description = description
        self.error = error
        self.summary = summary
        self.calls = 0

    def complete_json(self, *, system: str, user: str, timeout_ms: int):
        if UPDATE_MARKER in system:
            self.calls += 1
            if self.error:
                raise self.error
            return {
                "description": self.description or "部署容器化应用到 Kubernetes",
                "steps": list(self.steps),
                "notes": ["注意 rollout"],
                "tags": ["kubernetes"],
                "change_summary": self.summary,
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
def db(config):
    database = Database(config).open()
    yield database
    database.close()


def add_procedure(db, memory_id="proc_01", data="部署 K8s 应用的流程"):
    db.write(
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id, "
        "attributed_to, task_type, created_at) VALUES (?, 'procedural_memory', ?, ?, ?, 't1', "
        "'agent', 'deployment', '2026-12-05T10:00:00Z')",
        (memory_id, data, f"hash_{memory_id}", data),
    )


def write_skill(directory, *, name="deploy-k8s-app", status="active", scope_level="global",
                sources=("proc_01",), steps=("构建镜像", "应用清单"), version="1.0.0",
                changelog="CHANGELOG.md", with_changelog_file=False):
    fields = SkillFields(
        name=name,
        description="部署容器化应用到 Kubernetes",
        version=version,
        status=status,
        scope_level=scope_level,
        source_memory_ids=tuple(sources),
        approved_by="user" if scope_level == "global" and status == "active" else None,
        approved_at="2026-12-05T10:30:00Z" if scope_level == "global" and status == "active" else None,
        tags=("kubernetes",),
        changelog=changelog,
        created_at="2026-12-05",
        updated_at="2026-12-05",
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "SKILL.md"
    path.write_text(frontmatter.render(fields.to_mapping(), render_body(tuple(steps), ("注意 rollout",))), encoding="utf-8")
    if with_changelog_file:
        (directory / "CHANGELOG.md").write_text("# Changelog\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------ 版本

def test_bump_version_semantics():
    assert bump_version("1.2.3", destructive=True) == "1.3.0"
    assert bump_version("1.2.3", destructive=False) == "1.2.4"
    assert bump_version("not-semver", destructive=True) == "1.0.0"


# ------------------------------------------------------------------ 项目级更新

def test_project_update_applies_and_bumps_minor_when_steps_change(db, config, tmp_path):
    add_procedure(db)
    project = tmp_path / "Apollo"
    path = write_skill(project_skill_dir(project, "deploy-k8s-app"), scope_level="project")

    outcome = SkillUpdater(db, config, FakeUpdateLLM(steps=("构建镜像", "应用清单", "验证 rollout"))).update_skill(
        "deploy-k8s-app", "project", "source_changed", project_root=project
    )

    assert outcome.status == "applied"
    assert outcome.destructive is True
    assert outcome.version == "1.1.0"
    document = parse_skill(path.read_text(encoding="utf-8"))
    assert len(document.body.steps) == 3
    assert document.fields.version == "1.1.0"
    # 项目级 Skill 不需要审批人
    assert document.fields.approved_by is None


def test_project_update_bumps_patch_when_only_description_changes(db, config, tmp_path):
    add_procedure(db)
    project = tmp_path / "Apollo"
    write_skill(project_skill_dir(project, "deploy-k8s-app"), scope_level="project")

    outcome = SkillUpdater(
        db, config, FakeUpdateLLM(description="部署应用到 K8s（含 kustomize）")
    ).update_skill("deploy-k8s-app", "project", "manual", project_root=project)

    assert outcome.version == "1.0.1"
    assert outcome.destructive is False


# ------------------------------------------------------------------ 全局更新

def test_global_non_destructive_update_applies_without_approval(db, config):
    add_procedure(db)
    path = write_skill(global_skill_dir(config, "deploy-k8s-app"), with_changelog_file=True)

    outcome = SkillUpdater(
        db, config, FakeUpdateLLM(description="部署容器化应用到 Kubernetes 集群")
    ).update_skill("deploy-k8s-app", "global", "consistency_check")

    assert outcome.status == "applied"
    assert outcome.destructive is False
    document = parse_skill(path.read_text(encoding="utf-8"))
    assert document.fields.approved_at == "2026-12-05T10:30:00Z"  # 审批时间不变
    assert document.fields.last_reviewed_at  # 新增复核时间
    changelog = (path.parent / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [1.0.1]" in changelog
    assert "consistency_check" in changelog


def test_global_destructive_update_requires_approval(db, config):
    add_procedure(db)
    path = write_skill(global_skill_dir(config, "deploy-k8s-app"))
    original = path.read_text(encoding="utf-8")

    outcome = SkillUpdater(
        db, config, FakeUpdateLLM(steps=("构建镜像", "使用 kustomize 应用清单"))
    ).update_skill("deploy-k8s-app", "global", "source_changed")

    assert outcome.status == "pending"
    assert outcome.approval_id is not None
    assert path.read_text(encoding="utf-8") == original  # 正式目录未被改动
    draft = pending_skill_dir(config, "deploy-k8s-app") / "SKILL.md"
    assert draft.is_file()
    document = parse_skill(draft.read_text(encoding="utf-8"))
    assert document.fields.status == "pending_approval"
    assert document.fields.version == "1.1.0"


def test_update_without_sources_is_skipped(db, config):
    path = write_skill(global_skill_dir(config, "deploy-k8s-app"))
    outcome = SkillUpdater(db, config, FakeUpdateLLM()).update_skill("deploy-k8s-app", "global")
    assert outcome.status == "skipped"
    assert outcome.reason == "no_source_memories"
    assert path.is_file()


def test_update_llm_failure_leaves_skill_untouched(db, config):
    add_procedure(db)
    path = write_skill(global_skill_dir(config, "deploy-k8s-app"))
    original = path.read_text(encoding="utf-8")

    outcome = SkillUpdater(db, config, FakeUpdateLLM(error=LLMUnavailableError("down"))).update_skill(
        "deploy-k8s-app", "global"
    )

    assert outcome.status == "skipped"
    assert "draft_failed" in (outcome.reason or "")
    assert path.read_text(encoding="utf-8") == original


def test_update_missing_skill_raises(db, config):
    with pytest.raises(SchemaValidationError):
        SkillUpdater(db, config, FakeUpdateLLM()).update_skill("nope", "global")


# ------------------------------------------------------------------ 废弃 / 删除 / 恢复

def test_deprecate_marks_status_and_keeps_file(db, config):
    path = write_skill(global_skill_dir(config, "deploy-k8s-app"))
    outcome = SkillLifecycle(db, config).deprecate_skill("deploy-k8s-app", "global", "已过时")

    assert outcome.action == "deprecated"
    assert path.is_file()
    assert "status: deprecated" in path.read_text(encoding="utf-8")


def test_delete_requires_confirm(db, config):
    write_skill(global_skill_dir(config, "deploy-k8s-app"))
    lifecycle = SkillLifecycle(db, config)
    with pytest.raises(SchemaValidationError):
        lifecycle.delete_skill("deploy-k8s-app", "global")

    outcome = lifecycle.delete_skill("deploy-k8s-app", "global", confirm=True)
    assert outcome.action == "deleted"
    assert not global_skill_dir(config, "deploy-k8s-app").exists()


def test_restore_project_skill_is_direct(db, config, tmp_path):
    project = tmp_path / "Apollo"
    path = write_skill(
        project_skill_dir(project, "deploy-k8s-app"), scope_level="project", status="deprecated"
    )
    outcome = SkillLifecycle(db, config).restore_skill("deploy-k8s-app", "project", project_root=project)

    assert outcome.action == "restored"
    assert "status: active" in path.read_text(encoding="utf-8")


def test_restore_global_skill_requires_reapproval(db, config):
    path = write_skill(global_skill_dir(config, "deploy-k8s-app"), status="deprecated")

    outcome = SkillLifecycle(db, config).restore_skill("deploy-k8s-app", "global")

    assert outcome.action == "pending_approval"
    assert outcome.approval_id is not None
    assert "status: deprecated" in path.read_text(encoding="utf-8")  # 未批准前保持废弃
    assert (pending_skill_dir(config, "deploy-k8s-app") / "request.json").is_file()


def test_restore_pending_draft_is_reused(db, config):
    write_skill(global_skill_dir(config, "deploy-k8s-app"), status="deprecated")
    lifecycle = SkillLifecycle(db, config)
    first = lifecycle.restore_skill("deploy-k8s-app", "global")
    second = lifecycle.restore_skill("deploy-k8s-app", "global")

    assert first.approval_id == second.approval_id
    assert second.reason == "reused_pending_draft"
    assert len(ApprovalStore(config, db).list_pending()) == 1
