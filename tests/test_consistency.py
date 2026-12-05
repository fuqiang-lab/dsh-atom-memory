"""§6.5 一致性校验 + §6.8 调度任务测试。"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import pytest

from ams import frontmatter
from ams.config import Config
from ams.errors import LLMUnavailableError
from ams.maintenance import (
    ACTION_DEPRECATE,
    ACTION_NEEDS_UPDATE,
    ConsistencyChecker,
    Scheduler,
)
from ams.maintenance.consistency import (
    CONSISTENCY_FILE,
    ISSUE_FRONTMATTER,
    ISSUE_NAME_CONFLICT,
    ISSUE_NAME_MISMATCH,
    ISSUE_SOURCE_ALL_MISSING,
    ISSUE_SOURCE_PARTIAL_MISSING,
    ISSUE_STEPS_DRIFT,
)
from ams.skills import SkillFields, render_body
from ams.skills.paths import global_skill_dir, pending_skill_dir, project_skill_dir
from ams.skills.pending import ApprovalStore
from ams.storage import Database

DIM = 4
COMPARE_MARKER = "一致性校验器"


class FakeCompareLLM:
    def __init__(self, *, drift=False, reasons=None, error=None):
        self.drift = drift
        self.reasons = reasons or ["源记忆改为 kustomize，Skill 仍是 kubectl apply -f"]
        self.error = error
        self.calls = 0

    def complete_json(self, *, system: str, user: str, timeout_ms: int):
        if COMPARE_MARKER in system:
            self.calls += 1
            if self.error:
                raise self.error
            return {"drift": self.drift, "reasons": self.reasons if self.drift else []}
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
        "attributed_to, task_type, steps_json, created_at) VALUES (?, 'procedural_memory', ?, ?, ?, "
        "'t1', 'agent', 'deployment', ?, '2026-12-05T10:00:00Z')",
        (
            memory_id,
            data,
            f"hash_{memory_id}",
            data,
            json.dumps([{"order": 1, "action": "构建镜像", "command": "docker build"}], ensure_ascii=False),
        ),
    )


def write_skill(
    directory,
    *,
    name="deploy-k8s-app",
    status="active",
    scope_level="global",
    sources=("proc_01",),
    approved_by="user",
    steps=("构建镜像", "应用清单"),
    body_override=None,
):
    """直接落盘构造样本（绕过渲染门禁，便于造边界数据）。"""
    directory.mkdir(parents=True, exist_ok=True)
    fields = SkillFields(
        name=name,
        description="部署容器化应用到 Kubernetes",
        version="1.0.0",
        status=status,
        scope_level=scope_level,
        source_memory_ids=tuple(sources),
        approved_by=approved_by,
        approved_at="2026-12-05T10:30:00Z" if scope_level == "global" and status == "active" else None,
        tags=("kubernetes",),
        created_at="2026-12-05",
        updated_at="2026-12-05",
    )
    text = body_override or frontmatter.render(fields.to_mapping(), render_body(tuple(steps), ("注意 rollout",)))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "SKILL.md"  # 目录名就是 skill 名（由 *_skill_dir 决定）
    path.write_text(text, encoding="utf-8")
    return path


# ------------------------------------------------------------------ 一致性校验

def test_clean_skill_reports_ok_and_writes_meta(db, config):
    add_procedure(db)
    path = write_skill(global_skill_dir(config, "deploy-k8s-app"))

    report = ConsistencyChecker(db, config).check_skill(path, "global")

    assert report.ok, report
    meta = json.loads((path.parent / CONSISTENCY_FILE).read_text(encoding="utf-8"))
    assert meta["schema_version"] == "1.0"
    assert meta["source_hash"] and meta["skill_content_hash"]
    assert meta["last_checked_at"]


def test_unchanged_skill_skips_llm_on_second_run(db, config):
    add_procedure(db)
    path = write_skill(global_skill_dir(config, "deploy-k8s-app"))
    llm = FakeCompareLLM(drift=True)
    checker = ConsistencyChecker(db, config, llm)

    checker.check_skill(path, "global")
    assert llm.calls == 1  # 首次：无历史哈希，必须比一次

    checker.check_skill(path, "global")
    assert llm.calls == 1  # 内容与源记忆都没变 → 哈希短路


def test_source_change_triggers_llm_again(db, config):
    add_procedure(db)
    path = write_skill(global_skill_dir(config, "deploy-k8s-app"))
    llm = FakeCompareLLM(drift=True)
    checker = ConsistencyChecker(db, config, llm)
    checker.check_skill(path, "global")

    db.write("UPDATE memories SET data = ? WHERE id = 'proc_01'", ("部署改用 kustomize 的流程",))
    report = checker.check_skill(path, "global")

    assert llm.calls == 2
    assert ISSUE_STEPS_DRIFT in report.issues
    assert report.action == ACTION_NEEDS_UPDATE


def test_all_sources_missing_deprecates_skill(db, config):
    path = write_skill(global_skill_dir(config, "deploy-k8s-app"), sources=("proc_gone",))

    report = ConsistencyChecker(db, config).check_skill(path, "global")

    assert ISSUE_SOURCE_ALL_MISSING in report.issues
    assert report.action == ACTION_DEPRECATE
    text = path.read_text(encoding="utf-8")
    assert "status: deprecated" in text
    assert path.is_file()  # §6.4：只标记，不删文件


def test_partial_source_missing_does_not_deprecate(db, config):
    add_procedure(db)
    path = write_skill(global_skill_dir(config, "deploy-k8s-app"), sources=("proc_01", "proc_gone"))

    report = ConsistencyChecker(db, config).check_skill(path, "global")

    assert ISSUE_SOURCE_PARTIAL_MISSING in report.issues
    assert report.action is None
    assert "status: active" in path.read_text(encoding="utf-8")


def test_invalid_frontmatter_is_reported(db, config):
    path = write_skill(
        global_skill_dir(config, "deploy-k8s-app"),
        body_override="没有 frontmatter 的 SKILL.md",
    )
    report = ConsistencyChecker(db, config).check_skill(path, "global")
    assert ISSUE_FRONTMATTER in report.issues


def test_name_directory_mismatch_is_reported(db, config):
    add_procedure(db)
    directory = config.agents_home_path / "skills" / "wrong-dir"
    path = write_skill(directory, name="deploy-k8s-app")

    report = ConsistencyChecker(db, config).check_skill(path, "global")

    assert ISSUE_NAME_MISMATCH in report.issues


def test_llm_failure_does_not_break_check(db, config):
    add_procedure(db)
    path = write_skill(global_skill_dir(config, "deploy-k8s-app"))
    checker = ConsistencyChecker(db, config, FakeCompareLLM(error=LLMUnavailableError("down")))

    report = checker.check_skill(path, "global")

    assert ISSUE_STEPS_DRIFT not in report.issues
    assert report.ok or ISSUE_STEPS_DRIFT not in report.issues


def test_check_all_reports_project_global_conflict(db, config, tmp_path):
    add_procedure(db)
    write_skill(global_skill_dir(config, "deploy-k8s-app"))
    project = tmp_path / "Apollo"
    write_skill(project_skill_dir(project, "deploy-k8s-app"), scope_level="project", approved_by=None)

    reports = ConsistencyChecker(db, config).check_all(project)

    conflicts = [report for report in reports if ISSUE_NAME_CONFLICT in report.issues]
    assert len(conflicts) == 1
    assert conflicts[0].scope_level == "project"


def test_pending_dir_is_not_scanned(db, config):
    path = write_skill(
        pending_skill_dir(config, "draft-skill"),
        name="draft-skill",
        status="pending_approval",
        approved_by=None,
    )
    assert path.is_file()
    reports = ConsistencyChecker(db, config).check_all()
    assert [report.skill_name for report in reports] == []


# ------------------------------------------------------------------ 调度任务

def test_scheduler_expires_pending_approvals(db, config):
    Approvals = ApprovalStore(config, db)
    from ams.skills import SkillDraft

    Approvals.create(
        SkillDraft(name="x", description="d", steps=("a",), scope_level="global"),
        trigger_reason="hit_count=3",
    )
    scheduler = Scheduler(db, config)

    assert scheduler.run_approval_timeout(force=True) == 1
    assert Approvals.list_pending() == []


def test_scheduler_consistency_and_reminder(db, config):
    add_procedure(db)
    write_skill(global_skill_dir(config, "deploy-k8s-app"))
    old = write_skill(global_skill_dir(config, "old-skill"), name="old-skill", status="deprecated")
    stamp = (datetime.now(timezone.utc) - timedelta(days=100)).timestamp()
    os.utime(old, (stamp, stamp))

    scheduler = Scheduler(db, config)
    summary = scheduler.run_all()

    assert len(summary.consistency) == 2
    assert summary.deprecation_reminders == ("old-skill",)


def test_recently_deprecated_skill_is_not_reminded(db, config):
    write_skill(global_skill_dir(config, "new-skill"), name="new-skill", status="deprecated")
    assert Scheduler(db, config).run_deprecation_reminder() == ()
