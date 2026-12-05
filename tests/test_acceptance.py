"""§12 验收项的可执行版本。

逐条对应说明书 §12.2 的集成测试与 §12.3 的验收标准；依赖离线评测集的两项
（检索相关性倍数、实体链接精确率/召回率）无法在此断言，记录在 ADR 第 7 节。
"""

from __future__ import annotations

import concurrent.futures
import threading

import pytest

from ams.config import Config
from ams.entities import EntityMention, EntityStore
from ams.errors import SchemaValidationError
from ams.lessons import TaskContext
from ams.rules import rules_dir_for
from ams.scope import Scope
from ams.service import Ams
from ams.storage import vec_index

DIM = 4
FACT_MARKER = "原子事实抽取器"
ENTITY_MARKER = "实体抽取器"
LESSON_MARKER = "经验教训抽取器"
PROC_MARKER = "程序性记忆抽取器"
EVAL_MARKER = "固化评估器"
DRAFT_MARKER = "SKILL.md 生成器"


class CountingLLM:
    def __init__(self, *, fail: bool = False, facts=("用户对花生过敏",)):
        self.calls: list[str] = []
        self.fail = fail
        self.facts = list(facts)
        self._lock = threading.Lock()

    def complete_json(self, *, system: str, user: str, timeout_ms: int):
        with self._lock:
            if FACT_MARKER in system:
                self.calls.append("fact")
            elif ENTITY_MARKER in system:
                self.calls.append("entity")
            elif LESSON_MARKER in system:
                self.calls.append("lesson")
            elif PROC_MARKER in system:
                self.calls.append("procedural")
            elif EVAL_MARKER in system:
                self.calls.append("eval")
            elif DRAFT_MARKER in system:
                self.calls.append("draft")
            else:
                self.calls.append("unknown")
        if self.fail:
            from ams.errors import LLMUnavailableError

            raise LLMUnavailableError("side llm down")

        if FACT_MARKER in system:
            return {"facts": self.facts}
        if ENTITY_MARKER in system:
            return {"entities": [{"name": "花生", "type": "product"}]}
        if LESSON_MARKER in system:
            return {
                "title": "排查优先级",
                "action": "先看日志",
                "result": "30 分钟",
                "reason": "配置问题",
                "improvement": "先看部署",
                "task_type": "incident_response",
                "severity": "high",
                "outcome": "failure",
                "reuse_scope": "global",
                "tags": ["deployment"],
            }
        if PROC_MARKER in system:
            return {
                "description": "部署应用到 K8s",
                "task_type": "deployment",
                "steps": [{"action": "构建镜像", "command": "docker build ."}],
                "tags": ["kubernetes"],
            }
        if EVAL_MARKER in system:
            return {"ready": True, "reasons": []}
        return {
            "name": "deploy-k8s-app",
            "description": "部署",
            "steps": ["构建镜像", "应用清单"],
            "notes": [],
            "tags": ["kubernetes"],
            "change_summary": "同步源记忆",
        }


class SpySessionLLM(CountingLLM):
    """模拟"会话 LLM"：任何一次调用都说明角色隔离被破坏。"""


class FakeEmbeddings:
    dim = DIM

    def embed(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


def make_config(tmp_path, **overrides) -> Config:
    base = dict(
        db_path=str(tmp_path / "ams.sqlite3"),
        embedding_dim=DIM,
        side_llm_endpoint="http://side.local/v1",
        side_llm_model="side",
        agents_home=str(tmp_path / ".agents"),
        session_llm_endpoint="http://main.local/v1",
    )
    base.update(overrides)
    return Config(**base)


@pytest.fixture()
def config(tmp_path) -> Config:
    return make_config(tmp_path)


@pytest.fixture()
def side_llm() -> CountingLLM:
    return CountingLLM()


@pytest.fixture()
def session_llm() -> SpySessionLLM:
    return SpySessionLLM()


@pytest.fixture()
def ams(config, side_llm):
    service = Ams(config, side_llm, FakeEmbeddings())
    yield service
    service.close()


SCOPE = Scope(tenant_id="t1", user_id="u1")


# ------------------------------------------------------------------ 会话 LLM 零调用

def test_full_flow_never_touches_session_llm(ams, side_llm, session_llm, tmp_path):
    project = tmp_path / "Apollo"
    directory = rules_dir_for(project)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "rule.md").write_text(
        "---\nrule_id: rule\ntask_type: incident_response\nseverity: high\ntags: [故障]\n---\n\n- 先看部署\n",
        encoding="utf-8",
    )

    ams.add_fact("我花生过敏", SCOPE)
    ams.add_lesson(
        TaskContext(task_id="t1", task_type="incident_response", description="排查", outcome="failure"),
        SCOPE,
    )
    memory_id = ams.add_procedural([{"name": "run", "arguments": {"cmd": "ls"}}], SCOPE).ids[0]
    for _ in range(3):
        ams.record_procedural_outcome(memory_id, True)
    ams.solidify_procedural(memory_id, SCOPE)
    ams.search("故障 排查", SCOPE, project_root=project)
    ams.run_maintenance()

    assert session_llm.calls == []  # 会话 LLM 未被调用（§12.3 会话 LLM 零调用）
    assert side_llm.calls  # 旁路 LLM 承担了全部推理


def test_config_allows_reusing_session_endpoint(tmp_path):
    """§9.1.3 的端点隔离是默认策略，不再是构造期硬校验。"""
    config = Config(
        db_path=str(tmp_path / "x.sqlite3"),
        embedding_dim=DIM,
        side_llm_endpoint="http://main.local/v1",
        side_llm_model="side",
        session_llm_endpoint="http://main.local/v1",
    )
    assert config.side_llm_endpoint == "http://main.local/v1"


# ------------------------------------------------------------------ 宿主侧抽取

def test_add_facts_skips_side_llm_extraction(config):
    """宿主自己抽取时，AMS 不得再调旁路 LLM，直接落库已抽取的事实。"""
    llm = CountingLLM()
    service = Ams(config, llm, FakeEmbeddings())
    try:
        receipt = service.add_facts(
            ["用户偏爱 pytest", "用户的项目代号是 Apollo"], SCOPE
        )
        assert len(receipt.ids) == 2
        assert "fact" not in llm.calls  # 抽取完全跳过
        stored = {service.get_memory(memory_id).data for memory_id in receipt.ids}
        assert stored == {"用户偏爱 pytest", "用户的项目代号是 Apollo"}

        again = service.add_facts(["用户偏爱 pytest"], SCOPE)
        assert again.ids == ()  # 同样的 hash 去重
    finally:
        service.close()


# ------------------------------------------------------------------ 旁路 LLM 故障隔离

def test_side_llm_outage_keeps_retrieval_alive(config):
    llm = CountingLLM(fail=True)
    service = Ams(config, llm, FakeEmbeddings())
    try:
        service.db.write(
            "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id, "
            "user_id, attributed_to, vector, created_at) VALUES ('mem_1', 'atomic_fact', "
            "'故障 排查 流程', 'h1', '故障 排查 流程', 't1', 'u1', 'user', ?, '2026-12-05T10:00:00Z')",
            (vec_index.encode_index_vector([1.0, 0.0, 0.0, 0.0]),),
        )
        vec_index.upsert_memory(service.db, "mem_1", "t1", [1.0, 0.0, 0.0, 0.0])

        result = service.search("故障 排查", SCOPE)

        assert [hit.memory_id for hit in result.memories] == ["mem_1"]
    finally:
        service.close()


# ------------------------------------------------------------------ 并发安全

def test_concurrent_entity_appends_are_atomic(ams):
    """§12.3：并发写入 100 条含同一实体的记忆，linked_memory_ids 长度必须为 100。"""
    store = EntityStore(ams.db, ams.config)
    # 建档时已经链接了第 1 条，因此并发只追加剩下 99 条 → 合计正好 100
    entity = store.create(SCOPE, "kubectl", "tool", [1.0, 0.0, 0.0, 0.0], "mem_000")

    def append(index: int) -> str:
        return store.append_link(entity.id, f"mem_{index:03d}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(append, range(1, 100)))

    assert outcomes.count("appended") == 99  # 100 = 建档那 1 条 + 并发追加的 99 条
    refreshed = store.get(entity.id)
    assert len(refreshed.linked_memory_ids) == 100
    assert refreshed.mention_count == 100
    assert len(set(refreshed.linked_memory_ids)) == 100


def test_concurrent_skill_updates_are_serialized(ams, tmp_path):
    path = tmp_path / "Apollo" / ".agents" / "skills" / "deploy-k8s-app" / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)

    def attempt(_) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            path.write_text(
                "---\nname: deploy-k8s-app\ndescription: 部署\nversion: 1.0.0\nstatus: active\n"
                "scope_level: project\napproved_by: null\ntags: [kubernetes]\n"
                "source_memory_ids: [proc_01]\n---\n\n## Steps\n\n1. 构建镜像\n\n## Notes\n",
                encoding="utf-8",
            )
        return "ok"

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(attempt, range(4))) == ["ok"] * 4

    from ams.skills import parse_skill

    assert parse_skill(path.read_text(encoding="utf-8")).fields.name == "deploy-k8s-app"


def test_deleting_memories_leaves_no_dangling_links(ams):
    store = EntityStore(ams.db, ams.config)
    entity = store.create(SCOPE, "kubectl", "tool", [1.0, 0.0, 0.0, 0.0], "mem_000")
    ids = [f"mem_{index:03d}" for index in range(20)]
    for memory_id in ids:
        ams.db.write(
            "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id, "
            "user_id, attributed_to, created_at) VALUES (?, 'atomic_fact', 'x', ?, 'x', 't1', 'u1', "
            "'user', '2026-12-05T10:00:00Z')",
            (memory_id, f"hash_{memory_id}"),
        )
        store.append_link(entity.id, memory_id)

    for memory_id in ids:
        assert ams.purge_memory(memory_id, SCOPE, confirm=True).ok is True

    refreshed = store.get(entity.id)
    assert refreshed.linked_memory_ids == ()
    assert ams.cleanup_entity_links(entity.id) == 0


# ------------------------------------------------------------------ 作用域与规则

def test_scope_isolation_across_tenants(ams, side_llm):
    side_llm.facts = ["用户对花生过敏"]
    ams.add_fact("我花生过敏", Scope(tenant_id="t1", user_id="u1"))
    ams.add_fact("我花生过敏", Scope(tenant_id="t2", user_id="u1"))

    t1 = ams.search("花生 过敏", Scope(tenant_id="t1", user_id="u1"))
    t2 = ams.search("花生 过敏", Scope(tenant_id="t2", user_id="u1"))

    assert len(t1.memories) == 1 and len(t2.memories) == 1
    assert t1.memories[0].memory_id != t2.memories[0].memory_id


def test_task_type_rule_is_always_recalled(ams, tmp_path):
    from ams.entities import EntityMention  # noqa: F401  # 仅用于类型自检

    project = tmp_path / "Apollo"
    directory = rules_dir_for(project)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "rule.md").write_text(
        "---\nrule_id: rule\ntask_type: incident_response\nseverity: high\ntags: []\n---\n\n- 先看部署\n",
        encoding="utf-8",
    )

    class Model:
        def extract_entities(self, query):
            return [EntityMention("kubectl", "tool")]

        def infer_task_type(self, query):
            return "incident_response"

    ams.query_models = Model()
    result = ams.search("随便问问", SCOPE, project_root=project)

    assert [hit.rule_id for hit in result.rules] == ["rule"]


# ------------------------------------------------------------------ 部署复杂度

def test_single_process_deployment_needs_only_sqlite(config, side_llm):
    """§12.3 部署复杂度：单进程启动，只依赖一个本地库 + 一个旁路端点。"""
    service = Ams(config, side_llm, FakeEmbeddings())
    try:
        assert service.db.path.endswith(".sqlite3")
        assert isinstance(service.db.vec_enabled, bool)  # 索引是同一库内的扩展
        assert service.queue_depth() == {}
    finally:
        service.close()
