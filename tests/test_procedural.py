"""§5.1.5 程序性记忆写入 + 命中回写测试，含到固化触发的端到端链路。"""

from __future__ import annotations

import json

import pytest

from ams.config import Config
from ams.errors import LLMUnavailableError, SchemaValidationError
from ams.lessons import TaskContext, ToolCall
from ams.memories import (
    MemoryStore,
    ProceduralWriter,
    parse_procedural,
    render_trace,
)
from ams.scope import Scope
from ams.skills import SkillSolidifier
from ams.storage import Database

DIM = 4
PROC_MARKER = "程序性记忆抽取器"
EVAL_MARKER = "固化评估器"
DRAFT_MARKER = "SKILL.md 生成器"


class FakeEmbeddings:
    dim = DIM

    def __init__(self, default=None):
        self.default = default or [1.0, 0.0, 0.0, 0.0]

    def embed(self, texts):
        return [list(self.default) for _ in texts]


class RoutedLLM:
    def __init__(self, *, procedural=None, error=None):
        self.procedural = procedural if procedural is not None else procedural_payload()
        self.error = error
        self.calls: list[str] = []

    def complete_json(self, *, system: str, user: str, timeout_ms: int):
        if PROC_MARKER in system:
            self.calls.append("procedural")
            if self.error:
                raise self.error
            return self.procedural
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
        raise AssertionError(f"未知提示词：{system[:40]}")


def procedural_payload(**overrides):
    payload = {
        "description": "部署容器化应用到 Kubernetes",
        "task_type": "deployment",
        "steps": [
            {"action": "构建镜像", "command": "docker build -t app:latest ."},
            {"action": "应用清单", "command": "kubectl apply -f k8s/"},
        ],
        "tags": ["kubernetes", "deployment"],
    }
    payload.update(overrides)
    return payload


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


SCOPE = Scope(tenant_id="t1", agent_id="ops_agent")

TRACE = [
    ToolCall(name="run_command", arguments={"cmd": "docker build -t app:latest ."}, result="ok"),
    ToolCall(name="run_command", arguments={"cmd": "kubectl apply -f k8s/"}, result="applied"),
]


def build(db, config, llm=None) -> ProceduralWriter:
    return ProceduralWriter(db, config, llm or RoutedLLM(), FakeEmbeddings())


# ------------------------------------------------------------------ 解析

def test_parse_procedural_renumbers_and_trims():
    draft = parse_procedural(
        {
            "description": "部署",
            "steps": [{"order": 7, "action": "  构建镜像 "}, {"step": "应用清单", "command": " kubectl apply -f k8s/ "}],
        }
    )
    assert [step.order for step in draft.steps] == [1, 2]
    assert draft.steps[0].action == "构建镜像"
    assert draft.steps[1].command == "kubectl apply -f k8s/"
    assert draft.task_type == "general"


def test_parse_procedural_rejects_empty_steps():
    with pytest.raises(SchemaValidationError):
        parse_procedural({"description": "x", "steps": []})
    with pytest.raises(SchemaValidationError):
        parse_procedural({"steps": [{"action": "  "}]})


def test_render_trace_includes_tool_arguments():
    text = render_trace(TRACE)
    assert "docker build" in text
    assert text.count("工具：run_command") == 2


# ------------------------------------------------------------------ 写入

def test_add_procedural_writes_row_with_steps(db, config):
    result = build(db, config).add_procedural(TRACE, SCOPE)

    assert result.memory_id is not None
    assert result.step_count == 2
    record = MemoryStore(db, config).get(result.memory_id)
    assert record is not None
    assert record.memory_type == "procedural_memory"
    assert record.task_type == "deployment"
    assert [step["action"] for step in record.steps] == ["构建镜像", "应用清单"]
    assert record.steps[0]["order"] == 1
    assert record.hit_count == 0 and record.success_count == 0
    assert record.solidified is False
    assert record.entity_link_status == "skipped"  # 不进检索池，不做实体链接（I19）
    assert record.tags == ("kubernetes", "deployment")


def test_add_procedural_is_idempotent_by_step_content(db, config):
    writer = build(db, config)
    first = writer.add_procedural(TRACE, SCOPE)
    second = writer.add_procedural(TRACE, SCOPE)

    assert first.memory_id is not None
    assert second.duplicate is True
    assert second.memory_id is None
    assert db.scalar("SELECT count(*) FROM memories") == 1


def test_failed_trace_is_not_stored_by_default(db, config):
    llm = RoutedLLM()
    result = build(db, config, llm).add_procedural(TRACE, SCOPE, success=False)

    assert result.skipped_reason == "unsuccessful_trace"
    assert llm.calls == []
    assert db.scalar("SELECT count(*) FROM memories") == 0


def test_failed_trace_can_be_stored_explicitly(db, config):
    result = build(db, config).add_procedural(TRACE, SCOPE, success=False, store_failed=True)
    record = MemoryStore(db, config).get(result.memory_id)
    assert record.outcome == "failure"


def test_empty_trace_is_skipped(db, config):
    result = build(db, config).add_procedural([], SCOPE)
    assert result.skipped_reason == "empty_trace"


def test_llm_failure_propagates(db, config):
    with pytest.raises(LLMUnavailableError):
        build(db, config, RoutedLLM(error=LLMUnavailableError("side down"))).add_procedural(TRACE, SCOPE)
    assert db.scalar("SELECT count(*) FROM memories") == 0


def test_task_context_supplies_task_type_and_outcome(db, config):
    context = TaskContext(
        task_id="t1",
        task_type="deployment",
        description="部署应用",
        outcome="success",
        trace=tuple(TRACE),
    )
    result = build(db, config).add_procedural(context, SCOPE)
    record = MemoryStore(db, config).get(result.memory_id)
    assert record.task_type == "deployment"
    assert record.outcome == "success"


# ------------------------------------------------------------------ 命中回写

def test_record_outcome_increments_counters(db, config):
    memory_id = build(db, config).add_procedural(TRACE, SCOPE).memory_id
    writer = build(db, config)

    assert writer.record_outcome(memory_id, True) is True
    assert writer.record_outcome(memory_id, False) is True

    record = MemoryStore(db, config).get(memory_id)
    assert record.hit_count == 2
    assert record.success_count == 1
    assert record.last_hit_at is not None


def test_record_outcome_ignores_other_memory_types(db, config):
    db.write(
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id, "
        "attributed_to, created_at) VALUES ('mem_1', 'atomic_fact', 'x', 'h', 'x', 't1', 'user', '2026-12-05T10:00:00Z')"
    )
    assert build(db, config).record_outcome("mem_1", True) is False
    assert db.scalar("SELECT hit_count FROM memories WHERE id = 'mem_1'") == 0


# ------------------------------------------------------------------ 端到端：到达固化

def test_three_successful_reuses_trigger_solidification(db, config):
    """C2 + §5.3：命中计数与成功率把写入链路接到固化触发条件上。"""
    writer = build(db, config)
    memory_id = writer.add_procedural(TRACE, SCOPE).memory_id
    for _ in range(3):
        assert writer.record_outcome(memory_id, True) is True

    outcome = SkillSolidifier(db, config, RoutedLLM()).solidify_procedural(memory_id, SCOPE)

    assert outcome.status == "pending"  # 无 project_id → 走审批门禁
    assert outcome.approval_id is not None
    request_path = config.agents_home_path / "skills" / ".pending" / "deploy-k8s-app" / "request.json"
    request = json.loads(request_path.read_text(encoding="utf-8"))
    assert request["trigger_reason"] == "hit_count=3, success_rate=1.00"
    assert request["source_memory_ids"] == [memory_id]


def test_low_success_rate_blocks_solidification(db, config):
    writer = build(db, config)
    memory_id = writer.add_procedural(TRACE, SCOPE).memory_id
    for success in (True, False, False):
        writer.record_outcome(memory_id, success)

    outcome = SkillSolidifier(db, config, RoutedLLM()).solidify_procedural(memory_id, SCOPE)

    assert outcome.status == "skipped"
    assert "success_rate_below_threshold" in outcome.reason
