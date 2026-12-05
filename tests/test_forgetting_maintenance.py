"""遗忘维护五任务（增量改造指令 §2.4、P4 验收）。

- 过期清理**转软删除**而不是直接删除（给用户保留恢复窗口），并迁移链接；
- 隐私请求的软删除保留期为零，下一次清理直接物理清除；
- 取代链压缩、孤实体清理、溯源告警各自独立可触发；
- 任何一个任务失败都不阻塞其余任务。
"""

from __future__ import annotations

import json

import pytest

from ams import frontmatter
from ams.clock import add_days_iso
from ams.config import Config
from ams.entities.store import EntityStore
from ams.maintenance.forgetting import ForgettingMaintainer
from ams.memories.store import MemoryStore
from ams.scope import Scope
from ams.service import Ams
from ams.skills.model import SkillFields, render_body
from ams.skills.paths import global_skill_dir
from ams.storage import vec_index
from ams.storage.db import Database
from ams.storage.vectors import encode
from ams.text.tokenize import lemmatize

DIM = 4
SCOPE = Scope(tenant_id="t1")
VECTOR = [1.0, 0.0, 0.0, 0.0]
OLD = "2020-01-01T00:00:00Z"
NOW = "2026-12-05T10:00:00Z"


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
def db(config) -> Database:
    database = Database(config).open()
    yield database
    database.close()


@pytest.fixture()
def maintainer(db, config) -> ForgettingMaintainer:
    return ForgettingMaintainer(db, config)


def add_memory(
    db: Database,
    memory_id: str,
    *,
    created_at: str = NOW,
    expires_at: str | None = None,
    memory_type: str = "atomic_fact",
) -> str:
    columns = SCOPE.columns()
    text = f"记忆内容 {memory_id}"
    db.write(
        "INSERT INTO memories (id, memory_type, data, data_hash, text_lemmatized, tenant_id, "
        "user_id, agent_id, project_id, attributed_to, expires_at, vector, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'agent', ?, ?, ?)",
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
            expires_at,
            encode(VECTOR),
            created_at,
        ),
    )
    vec_index.upsert_memory(db, memory_id, columns["tenant_id"], VECTOR)
    return memory_id


def write_skill(directory, *, name: str, sources: tuple[str, ...], status: str = "active"):
    directory.mkdir(parents=True, exist_ok=True)
    fields = SkillFields(
        name=name,
        description="部署容器化应用",
        version="1.0.0",
        status=status,
        scope_level="global",
        source_memory_ids=sources,
        approved_by="user",
        approved_at="2026-12-05T10:30:00Z" if status == "active" else None,
        tags=("kubernetes",),
        created_at="2026-12-05",
        updated_at="2026-12-05",
    )
    text = frontmatter.render(fields.to_mapping(), render_body(("构建镜像",), ("注意 rollout",)))
    path = directory / "SKILL.md"
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------- 过期清理


def test_expiry_turns_into_soft_delete_and_migrates_links(db, config, maintainer):
    add_memory(db, "m_old", expires_at="2020-06-01T00:00:00Z")
    entity = EntityStore(db, config).create(SCOPE, "kubectl", "tool", VECTOR, "m_old")

    processed = maintainer.run_expiry(now=NOW)

    assert processed == 1
    record = MemoryStore(db, config).get("m_old")
    assert record.forgotten is True
    assert record.forget_reason == "expired"
    assert record.retention_until == add_days_iso(NOW, config.soft_delete_retention_days)
    updated = EntityStore(db, config).get(entity.id)
    assert updated.linked_memory_ids == ()
    assert updated.forgotten_memory_ids == ("m_old",)


def test_future_expiry_is_untouched(db, config, maintainer):
    add_memory(db, "m_future", expires_at="2099-01-01T00:00:00Z")

    assert maintainer.run_expiry(now=NOW) == 0
    assert MemoryStore(db, config).get("m_future").forgotten is False


def test_expiry_respects_limit(db, config, maintainer):
    for index in range(3):
        add_memory(db, f"m{index}", expires_at="2020-06-01T00:00:00Z")

    assert maintainer.run_expiry(now=NOW, limit=2) == 2
    assert maintainer.run_expiry(now=NOW, limit=2) == 1


# ---------------------------------------------------------------- 保留期清理


def test_retention_purge_only_clears_expired_windows(db, config, maintainer):
    store = MemoryStore(db, config)
    add_memory(db, "m_old")
    add_memory(db, "m_fresh")
    store.soft_delete("m_old", SCOPE, now=OLD)
    store.soft_delete("m_fresh", SCOPE, now=NOW)

    purged = maintainer.run_retention_purge(now=NOW)

    assert purged == 1
    assert store.get("m_old") is None
    assert store.get("m_fresh") is not None


def test_privacy_forget_is_purged_on_next_run(db, config, maintainer):
    store = MemoryStore(db, config)
    add_memory(db, "m_private")
    store.soft_delete("m_private", SCOPE, reason="privacy", now=NOW)

    assert maintainer.run_retention_purge(now=NOW) == 1
    assert store.get("m_private") is None


def test_retention_purge_respects_limit(db, config, maintainer):
    store = MemoryStore(db, config)
    for index in range(3):
        add_memory(db, f"m{index}")
        store.soft_delete(f"m{index}", SCOPE, reason="privacy", now=NOW)

    assert maintainer.run_retention_purge(now=NOW, limit=2) == 2
    assert maintainer.run_retention_purge(now=NOW, limit=2) == 1


# ---------------------------------------------------------------- 取代链压缩


def test_supersede_chain_is_compacted(db, config, maintainer):
    store = MemoryStore(db, config)
    for name in ("m_a", "m_b", "m_c"):
        add_memory(db, name)
    store.supersede("m_a", SCOPE, by_memory_id="m_b")
    store.supersede("m_b", SCOPE, by_memory_id="m_c")

    compacted = maintainer.run_supersede_compaction()

    assert compacted >= 1
    assert store.get("m_a").superseded_by == "m_c"
    assert store.get("m_b").superseded_by == "m_c"
    # 再跑一次应当无事可做（固定点）
    assert maintainer.run_supersede_compaction() == 0


def test_supersede_compaction_terminates_on_cycle(db, config, maintainer):
    store = MemoryStore(db, config)
    add_memory(db, "m_x")
    add_memory(db, "m_y")
    db.write("UPDATE memories SET superseded_by = 'm_y' WHERE id = 'm_x'")
    db.write("UPDATE memories SET superseded_by = 'm_x' WHERE id = 'm_y'")

    maintainer.run_supersede_compaction()

    # 环不能把指针压成自引用
    assert store.get("m_x").superseded_by != "m_x"
    assert store.get("m_y").superseded_by != "m_y"


# ---------------------------------------------------------------- 孤实体清理


def test_orphan_entities_are_removed_only_when_old_and_linkless(db, config, maintainer):
    entities = EntityStore(db, config)
    store = MemoryStore(db, config)

    # 1) 真正的孤儿：链接被硬删除清空，且创建时间久远
    add_memory(db, "m_gone")
    orphan = entities.create(SCOPE, "orphan", "tool", VECTOR, "m_gone")
    store.hard_delete("m_gone", SCOPE, confirm=True)
    db.write("UPDATE entities SET created_at = ? WHERE id = ?", (OLD, orphan.id))

    # 2) 只有已遗忘链接：可能还在保留期内、随时会恢复 → 不能删
    add_memory(db, "m_forgotten")
    recoverable = entities.create(SCOPE, "recoverable", "tool", VECTOR, "m_forgotten")
    store.soft_delete("m_forgotten", SCOPE, now=NOW)
    db.write("UPDATE entities SET created_at = ? WHERE id = ?", (OLD, recoverable.id))

    # 3) 有有效链接 → 不是孤儿
    add_memory(db, "m_live")
    alive = entities.create(SCOPE, "alive", "tool", VECTOR, "m_live")
    db.write("UPDATE entities SET created_at = ? WHERE id = ?", (OLD, alive.id))

    # 4) 真孤儿但太新：孤实体保留期远大于软删除保留期，不能误删
    fresh = entities.create(SCOPE, "fresh", "tool", VECTOR, "m_live")
    entities.remove_link(fresh.id, "m_live")

    removed = maintainer.run_orphan_entities(now=NOW)

    assert removed == 1
    assert entities.get(orphan.id) is None
    assert entities.get(recoverable.id) is not None
    assert entities.get(alive.id) is not None
    assert entities.get(fresh.id) is not None


def test_orphan_cleanup_respects_limit(db, config, maintainer):
    entities = EntityStore(db, config)
    store = MemoryStore(db, config)
    for index in range(3):
        add_memory(db, f"m{index}")
        entity = entities.create(SCOPE, f"e{index}", "tool", VECTOR, f"m{index}")
        store.hard_delete(f"m{index}", SCOPE, confirm=True)
        db.write("UPDATE entities SET created_at = ? WHERE id = ?", (OLD, entity.id))

    assert maintainer.run_orphan_entities(now=NOW, limit=2) == 2
    assert maintainer.run_orphan_entities(now=NOW, limit=2) == 1


# ---------------------------------------------------------------- 溯源一致性


def test_skill_with_only_forgotten_sources_warns_without_deprecating(db, config, maintainer):
    store = MemoryStore(db, config)
    add_memory(db, "m_src")
    store.soft_delete("m_src", SCOPE, now=NOW)
    path = write_skill(global_skill_dir(config, "deploy-k8s-app"), name="deploy-k8s-app", sources=("m_src",))

    warnings = maintainer.check_provenance(now=NOW)

    assert len(warnings) == 1 and "deploy-k8s-app" in warnings[0]
    # 只告警：status 必须还是 active，不能被自动废弃（P0 裁决 A 分层）
    assert "status: active" in path.read_text(encoding="utf-8")


def test_skill_with_visible_source_does_not_warn(db, config, maintainer):
    add_memory(db, "m_src")
    write_skill(global_skill_dir(config, "deploy-k8s-app"), name="deploy-k8s-app", sources=("m_src",))

    assert maintainer.check_provenance(now=NOW) == ()


def test_rule_and_lesson_sources_are_checked(db, config, maintainer, tmp_path):
    from ams.rules import rules_dir_for

    store = MemoryStore(db, config)
    add_memory(db, "m_src")
    store.soft_delete("m_src", SCOPE, now=NOW)

    project = tmp_path / "proj"
    directory = rules_dir_for(project)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "deploy-rule.md").write_text(
        "---\nrule_id: deploy-rule\ntask_type: deployment\nseverity: high\n"
        "tags: [kubernetes]\nsource_memory_ids: [m_src]\n---\n\n# 教训\n\n- 先看 diff\n",
        encoding="utf-8",
    )
    add_memory(db, "les_01", memory_type="lesson")
    db.write(
        "UPDATE memories SET source_memory_ids = ? WHERE id = 'les_01'",
        (json.dumps(["m_src"]),),
    )

    warnings = maintainer.check_provenance(project, now=NOW)

    assert any("rule" in warning for warning in warnings)
    assert any("lesson:les_01" in warning for warning in warnings)


# ---------------------------------------------------------------- 独立触发与隔离


def test_tasks_fail_independently(db, config, maintainer, monkeypatch):
    add_memory(db, "m_old", expires_at="2020-06-01T00:00:00Z")

    def boom(self, **kwargs):
        raise RuntimeError("purge 坏了")

    monkeypatch.setattr(ForgettingMaintainer, "run_retention_purge", boom)

    summary = maintainer.run_all(now=NOW)

    assert summary.expired_to_forgotten == 1  # 其余任务照常完成
    assert summary.failures and "retention_purge" in summary.failures[0]


def test_scheduler_and_facade_expose_forgetting_tasks(config):
    service = Ams(config, object(), _NoopEmbeddings())
    try:
        add_memory(service.db, "m_old", expires_at="2020-06-01T00:00:00Z")

        summary = service.run_forgetting_maintenance(now=NOW)

        assert summary.expired_to_forgotten == 1
        assert service.get_memory("m_old").forgotten is True

        combined = service.run_maintenance()
        assert combined.forgetting.failures == ()
    finally:
        service.close()


class _NoopEmbeddings:
    dim = DIM

    def embed(self, texts):  # pragma: no cover
        raise AssertionError("维护任务不应调用嵌入模型")
