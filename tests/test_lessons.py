"""§5.2 经验教训写入测试：结构化校验、双轨分流、规则文件格式、全局教训链接。"""

from __future__ import annotations

import pytest

from ams.config import Config
from ams.embeddings import entity_text
from ams.entities import EntityMention
from ams.errors import LLMUnavailableError, SchemaValidationError
from ams.lessons import (
    LessonDraft,
    LessonWriter,
    TaskContext,
    ToolCall,
    decide_scope,
    extract_lesson,
    parse_lesson,
    project_identities,
    render_rule_file,
    slugify,
)
from ams.memories import MemoryStore
from ams.rules import load_rules, rules_dir_for
from ams.scope import Scope
from ams.storage import Database

DIM = 4
LESSON_MARKER = "经验教训抽取器"
ENTITY_MARKER = "实体抽取器"


class FakeEmbeddings:
    dim = DIM

    def __init__(self, table=None, default=None):
        self.table = table or {}
        self.default = default or [1.0, 0.0, 0.0, 0.0]

    def embed(self, texts):
        return [list(self.table.get(text, self.default)) for text in texts]


class RoutedLLM:
    def __init__(self, *, lesson=None, entities=None, lesson_error=None, entity_error=None):
        self.lesson = lesson if lesson is not None else {}
        self.entities = {"entities": []} if entities is None else entities
        self.lesson_error = lesson_error
        self.entity_error = entity_error
        self.calls: list[str] = []

    def complete_json(self, *, system: str, user: str, timeout_ms: int):
        if LESSON_MARKER in system:
            self.calls.append("lesson")
            if self.lesson_error:
                raise self.lesson_error
            return self.lesson
        if ENTITY_MARKER in system:
            self.calls.append("entity")
            if self.entity_error:
                raise self.entity_error
            return self.entities
        raise AssertionError(f"未知提示词：{system[:40]}")


def lesson_payload(**overrides):
    payload = {
        "title": "排查生产故障的优先级",
        "action": "先检查日志再查部署历史",
        "result": "花了 30 分钟才定位到是最近的部署引起的",
        "reason": "日志中没有异常，问题出在配置",
        "improvement": "先看最近 2 小时的部署记录，再看日志",
        "task_type": "incident_response",
        "lesson_kind": "pitfall",
        "severity": "high",
        "outcome": "failure",
        "tags": ["deployment", "troubleshooting"],
        "reuse_scope": "global",
        "rule_id": "incident-priority",
    }
    payload.update(overrides)
    return payload


def make_config(**overrides) -> Config:
    base = dict(
        db_path=":memory:",
        embedding_dim=DIM,
        side_llm_endpoint="http://side.local/v1",
        side_llm_model="side",
        entity_match_threshold=0.85,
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
def project(tmp_path):
    root = tmp_path / "Apollo"
    root.mkdir()
    return root


def context(**overrides) -> TaskContext:
    base = dict(
        task_id="task_01",
        task_type="incident_response",
        description="排查线上 500",
        outcome="failure",
        trace=(ToolCall(name="run_command", arguments={"cmd": "tail -n 100 app.log"}),),
        error_summary="日志无异常",
    )
    base.update(overrides)
    return TaskContext(**base)


SCOPE = Scope(tenant_id="t1", user_id="u1")
PROJECT_SCOPE = Scope(tenant_id="t1", user_id="u1", project_id="Apollo")


# ------------------------------------------------------------------ 结构化校验

def test_parse_lesson_fills_defaults_and_enums():
    draft = parse_lesson(lesson_payload(severity=None))
    assert draft.severity == "medium"  # 非法/缺失落在默认值
    assert draft.lesson_kind == "pitfall"
    assert draft.tags == ("deployment", "troubleshooting")


def test_parse_lesson_rejects_missing_element():
    payload = lesson_payload()
    payload.pop("reason")
    with pytest.raises(SchemaValidationError) as excinfo:
        parse_lesson(payload)
    assert "reason" in str(excinfo.value)


def test_parse_lesson_rejects_invalid_enum():
    with pytest.raises(SchemaValidationError):
        parse_lesson(lesson_payload(severity="urgent"))


def test_parse_lesson_accepts_chinese_aliases():
    draft = parse_lesson(
        {
            "title": "t",
            "做了什么": "先看日志",
            "结果": "没定位到",
            "原因": "配置问题",
            "下次应该改变": "先看部署",
        }
    )
    assert draft.action == "先看日志"
    assert draft.improvement == "先看部署"


def test_extract_lesson_propagates_llm_failure(db, config):
    with pytest.raises(LLMUnavailableError):
        extract_lesson(
            RoutedLLM(lesson_error=LLMUnavailableError("side down")), context(), config
        )


def test_lesson_body_has_four_elements():
    body = parse_lesson(lesson_payload()).body()
    assert "当时做了什么" in body and "结果如何" in body
    assert "为什么" in body and "下次应该改变" in body


# ------------------------------------------------------------------ 作用域判定

def test_reuse_scope_from_llm_wins(project):
    draft = parse_lesson(lesson_payload(reuse_scope="project"))
    assert decide_scope(draft, SCOPE, project) == "project"

    forced = parse_lesson(lesson_payload(reuse_scope="global"))
    assert decide_scope(forced, PROJECT_SCOPE, project) == "global"


def test_project_identity_in_text_routes_to_project(project):
    draft = parse_lesson(
        lesson_payload(reuse_scope=None, improvement="Apollo 的网关要先扩容再发布")
    )
    assert decide_scope(draft, PROJECT_SCOPE, project) == "project"


def test_generic_lesson_without_identity_is_global(project):
    draft = parse_lesson(lesson_payload(reuse_scope=None))
    assert decide_scope(draft, PROJECT_SCOPE, project) == "global"


def test_project_identities_ignore_short_tokens(project):
    assert project_identities(Scope(tenant_id="t1", project_id="a"), project) == {"Apollo"}


# ------------------------------------------------------------------ 项目级落盘

def test_project_lesson_writes_rule_file(db, config, project):
    writer = LessonWriter(db, config, RoutedLLM(lesson=lesson_payload(reuse_scope="project")), FakeEmbeddings())

    result = writer.add_lesson(context(), PROJECT_SCOPE, project_root=project)

    assert result.scope_level == "project"
    assert result.path is not None and result.path.is_file()
    assert result.path == rules_dir_for(project) / "incident-priority.md"
    entry = load_rules(rules_dir_for(project)).entries[0]
    assert entry.rule_id == "incident-priority"
    assert entry.severity == "high"
    assert entry.task_type == "incident_response"
    assert entry.tags == ("deployment", "troubleshooting")
    assert "先看最近 2 小时的部署记录" in entry.body


def test_project_lesson_preserves_created_at_and_sources(db, config, project):
    writer = LessonWriter(db, config, RoutedLLM(lesson=lesson_payload(reuse_scope="project")), FakeEmbeddings())
    first = writer.add_lesson(context(), PROJECT_SCOPE, project_root=project)
    original = first.path.read_text(encoding="utf-8")
    created = original.split("created_at: ")[1].splitlines()[0]

    writer.add_lesson(context(), PROJECT_SCOPE, project_root=project)
    second = (rules_dir_for(project) / "incident-priority.md").read_text(encoding="utf-8")

    assert f"created_at: {created}" in second  # 重复同 rule_id 不刷新创建时间
    assert second.count("rule_id: incident-priority") == 1


def test_project_lesson_requires_project_root(db, config):
    writer = LessonWriter(db, config, RoutedLLM(lesson=lesson_payload(reuse_scope="project")), FakeEmbeddings())
    with pytest.raises(SchemaValidationError):
        writer.add_lesson(context(), PROJECT_SCOPE, project_root=None)


# ------------------------------------------------------------------ 全局落盘

def test_global_lesson_writes_memory_and_links_entities(db, config):
    llm = RoutedLLM(
        lesson=lesson_payload(reuse_scope="global"),
        entities={"entities": [{"name": "kubectl", "type": "tool"}]},
    )
    writer = LessonWriter(db, config, llm, FakeEmbeddings())

    result = writer.add_lesson(context(), PROJECT_SCOPE, project_root=None)

    assert result.scope_level == "global"
    assert result.memory_id is not None
    assert result.entity_status == "linked"

    record = MemoryStore(db, config).get(result.memory_id)
    assert record is not None
    assert record.memory_type == "lesson"
    assert record.project_id == ""  # 全局：project_id 为空（§4.1）
    assert record.lesson_kind == "pitfall"
    assert record.severity == "high"
    assert record.outcome == "failure"
    assert record.tags == ("deployment", "troubleshooting")
    assert record.entity_link_status == "linked"
    assert record.hit_count == 0 and record.success_count == 0


def test_global_lesson_is_idempotent_by_hash(db, config):
    llm = RoutedLLM(lesson=lesson_payload(reuse_scope="global"))
    writer = LessonWriter(db, config, llm, FakeEmbeddings())

    first = writer.add_lesson(context(), SCOPE)
    second = writer.add_lesson(context(), SCOPE)

    assert first.memory_id == second.memory_id
    assert second.duplicate is True
    assert db.scalar("SELECT count(*) FROM memories") == 1


def test_global_lesson_survives_entity_failure(db, config):
    llm = RoutedLLM(
        lesson=lesson_payload(reuse_scope="global"),
        entity_error=LLMUnavailableError("ner down"),
    )
    result = LessonWriter(db, config, llm, FakeEmbeddings()).add_lesson(context(), SCOPE)

    assert result.memory_id is not None
    assert result.entity_status == "skipped"
    record = MemoryStore(db, config).get(result.memory_id)
    assert record.entity_link_status == "skipped"


# ------------------------------------------------------------------ 工具函数

def test_slugify_is_filesystem_safe():
    assert slugify("Incident Priority!", "incident_response").startswith("incident-priority-")
    assert slugify("中文标题", "rule").startswith("rule-")
    assert all(char.isalnum() or char == "-" for char in slugify("a/b\\c:d", "x"))


def test_render_rule_file_matches_spec_shape():
    draft = parse_lesson(lesson_payload())
    text = render_rule_file(draft, rule_id="incident-priority", created_at="2026-12-05")
    assert text.startswith("---\nrule_id: incident-priority")
    assert "tags: [deployment, troubleshooting]" in text
    assert text.rstrip().endswith("下次应该改变**：" + draft.improvement)
