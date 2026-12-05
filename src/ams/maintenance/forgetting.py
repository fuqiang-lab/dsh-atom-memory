"""遗忘相关的维护任务（增量改造指令 §2.4）。

| 任务                 | 语义                                                         |
| :------------------- | :----------------------------------------------------------- |
| 过期清理             | 到点的记忆转**软删除**（不是直接删），给用户留恢复窗口        |
| 保留期清理           | 超过保留期的软删除记忆物理清除；隐私请求的保留期为零，当次即清 |
| 取代链压缩           | A→B、B→C 压成 A→C，避免链路过长                              |
| 孤实体清理           | 无有效链接、无已遗忘链接、且足够老的实体物理删除              |
| 溯源一致性校验       | 教训 / Skill / 规则的溯源全部已遗忘时**告警**，不级联删除     |

三条约束的来源：
- 隐私软删除跳过保留期（``retention_until`` 等于遗忘时刻），所以"保留期清理"这一个
  任务就同时负责普通到期与隐私立即清除，不需要第二个任务；
- 孤实体保留期远大于软删除保留期（``Config.validate`` 强制 ≥2 倍），否则会删掉
  "即将被恢复"的实体——被遗忘的链接会把它从孤儿候选里排除，这一层是双保险；
- 每个任务独立可调用、失败写进 ``failures`` 而不抛出，避免一个任务坏掉拖垮整轮维护。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ams.clock import add_days_iso, utc_now_iso
from ams.config import Config
from ams.memories.store import MemoryStore
from ams.rules import load_rules, rules_dir_for
from ams.scope import Scope
from ams.skills.paths import project_skills_root, skills_root
from ams.skills.render import parse_skill
from ams.storage import vec_index
from ams.storage.db import Database

SUPERSEDE_COMPACTION_ROUNDS = 32
DEFAULT_TASK_LIMIT = 500


@dataclass(frozen=True, slots=True)
class ForgettingSummary:
    """一轮遗忘维护的结果；``failures`` 非空表示某个任务失败但其余照常完成。"""

    expired_to_forgotten: int = 0
    purged: int = 0
    compacted_links: int = 0
    orphan_entities_removed: int = 0
    consistency_warnings: tuple[str, ...] = ()
    failures: tuple[str, ...] = ()


@dataclass(slots=True)
class ForgettingMaintainer:
    db: Database
    config: Config
    store: MemoryStore = field(init=False)

    def __post_init__(self) -> None:
        self.store = MemoryStore(self.db, self.config)

    # ------------------------------------------------------------ 过期 → 软删除

    def run_expiry(self, *, now: str | None = None, limit: int = DEFAULT_TASK_LIMIT) -> int:
        """把已到点的记忆转成软删除，返回处理条数。

        走 ``soft_delete`` 而不是直接 UPDATE：过期清理同样要迁移实体链接，
        否则实体路会继续返回"已经不该看见"的记忆。
        """
        moment = now or utc_now_iso()
        rows = self.db.query(
            "SELECT id, tenant_id, user_id, agent_id, project_id FROM memories "
            "WHERE expires_at IS NOT NULL AND expires_at <= ? AND forgotten_at IS NULL "
            "ORDER BY expires_at, id LIMIT ?",
            (moment, limit),
        )
        processed = 0
        for row in rows:
            outcome = self.store.soft_delete(
                row["id"], _scope_of_row(row), reason="expired", now=moment
            )
            if outcome.status == "forgotten":
                processed += 1
        return processed

    # ------------------------------------------------------------ 保留期清理

    def run_retention_purge(self, *, now: str | None = None, limit: int = DEFAULT_TASK_LIMIT) -> int:
        """物理清除超过保留期的软删除记忆，返回清除条数。

        隐私请求的 ``retention_until`` 等于遗忘时刻，因此下一次清理就会命中——
        不需要额外的"立即清除"分支。
        """
        moment = now or utc_now_iso()
        rows = self.db.query(
            "SELECT id, tenant_id, user_id, agent_id, project_id FROM memories "
            "WHERE forgotten_at IS NOT NULL AND retention_until IS NOT NULL "
            "AND retention_until <= ? ORDER BY retention_until, id LIMIT ?",
            (moment, limit),
        )
        purged = 0
        for row in rows:
            outcome = self.store.hard_delete(row["id"], _scope_of_row(row), confirm=True)
            if outcome.status == "deleted":
                purged += 1
        return purged

    # ------------------------------------------------------------ 取代链压缩

    def run_supersede_compaction(self, *, rounds: int = SUPERSEDE_COMPACTION_ROUNDS) -> int:
        """把取代链压成一步指向：A→B、B→C 变成 A→C。

        单条 UPDATE 迭代到不再变化；自引用与环通过"后继的后继不能是自己"排除，
        因此环不会让固定点迭代空转。
        """
        compacted = 0
        sql = """
        UPDATE memories
           SET superseded_by = (
                 SELECT successor.superseded_by FROM memories AS successor
                  WHERE successor.id = memories.superseded_by)
         WHERE superseded_by IS NOT NULL
           AND (SELECT successor.superseded_by FROM memories AS successor
                 WHERE successor.id = memories.superseded_by) IS NOT NULL
           AND (SELECT successor.superseded_by FROM memories AS successor
                 WHERE successor.id = memories.superseded_by) != memories.id
        """
        for _ in range(max(1, rounds)):
            changed = self.db.write(sql)
            if not changed:
                break
            compacted += changed
        return compacted

    # ------------------------------------------------------------ 孤实体清理

    def run_orphan_entities(self, *, now: str | None = None, limit: int = DEFAULT_TASK_LIMIT) -> int:
        """删除既无有效链接、也无已遗忘链接，且创建时间超过孤实体保留期的实体。

        "有已遗忘链接"同样算非孤儿：那条记忆可能还在保留期内、随时会被恢复。
        """
        moment = now or utc_now_iso()
        cutoff = add_days_iso(moment, -self.config.orphan_entity_retention_days)
        rows = self.db.query(
            "SELECT id FROM entities "
            "WHERE json_array_length(linked_memory_ids) = 0 "
            "AND json_array_length(forgotten_memory_ids) = 0 "
            "AND created_at <= ? ORDER BY created_at, id LIMIT ?",
            (cutoff, limit),
        )
        removed = 0
        for row in rows:
            self.db.write("DELETE FROM entities WHERE id = ?", (row["id"],))
            vec_index.delete_entity(self.db, row["id"])
            removed += 1
        return removed

    # ------------------------------------------------------------ 溯源一致性

    def check_provenance(
        self, project_root: str | Path | None = None, *, now: str | None = None
    ) -> tuple[str, ...]:
        """溯源字段全部指向已遗忘记忆时给出告警。

        只**告警**，不自动废弃：事实失效不代表派生结论失效（P0 裁决 A 分层）。
        "全部失效（行已不存在）→ deprecated" 仍由 §6.5 的 ``ConsistencyChecker`` 负责，
        两者分工：这里管"还在但已遗忘"，那里管"已经没了"。
        """
        moment = now or utc_now_iso()
        warnings: list[str] = []
        for label, path in self._provenance_files(project_root):
            sources = self._skill_sources(path)
            if not sources:
                continue
            visible, hidden = self._split_sources(sources, moment)
            if not visible:
                warnings.append(f"{label} 的溯源全部不可见（已遗忘/过期/被取代）：{', '.join(hidden)}")

        for row in self.db.query(
            "SELECT id, source_memory_ids FROM memories WHERE memory_type = 'lesson'"
        ):
            sources = tuple(_json_list(row["source_memory_ids"]))
            if not sources:
                continue
            visible, hidden = self._split_sources(sources, moment)
            if not visible:
                warnings.append(f"lesson:{row['id']} 的溯源全部不可见：{', '.join(hidden)}")
        return tuple(warnings)

    def _provenance_files(self, project_root: str | Path | None) -> list[tuple[str, Path]]:
        files: list[tuple[str, Path]] = []
        for label, root in (("skill", skills_root(self.config)),):
            files.extend(_skill_files(label, root))
        if project_root is not None:
            files.extend(_skill_files("project_skill", project_skills_root(project_root)))
            rules = rules_dir_for(project_root)
            if rules.is_dir():
                for path in sorted(rules.glob("*.md")):
                    files.append(("rule", path))
        return files

    def _skill_sources(self, path: Path) -> tuple[str, ...]:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return ()
        if path.parent.name == "rules":
            entry = next(
                (item for item in load_rules(path.parent).entries if item.path == path), None
            )
            return () if entry is None else entry.source_memory_ids
        try:
            return parse_skill(text, path=path).fields.source_memory_ids
        except Exception:  # 解析失败的 Skill 由 §6.5 报告 frontmatter 问题，这里不重复
            return ()

    def _split_sources(
        self, sources: tuple[str, ...], moment: str
    ) -> tuple[list[str], list[str]]:
        placeholders = ", ".join("?" for _ in sources)
        rows = self.db.query(
            "SELECT id, forgotten_at, expires_at, superseded_by FROM memories "
            f"WHERE id IN ({placeholders})",
            sources,
        )
        status = {
            row["id"]: (
                row["forgotten_at"] is None
                and row["superseded_by"] is None
                and (row["expires_at"] is None or row["expires_at"] > moment)
            )
            for row in rows
        }
        visible = [source for source in sources if status.get(source) is True]
        hidden = [source for source in sources if status.get(source) is not True]
        return visible, hidden

    # ------------------------------------------------------------ 组合

    def run_all(
        self,
        project_root: str | Path | None = None,
        *,
        now: str | None = None,
        limit: int = DEFAULT_TASK_LIMIT,
    ) -> ForgettingSummary:
        """五个任务依次执行；任何一个失败都只记录，不阻塞其余任务。"""
        failures: list[str] = []
        expired = _attempt(failures, "expiry", lambda: self.run_expiry(now=now, limit=limit))
        purged = _attempt(failures, "retention_purge", lambda: self.run_retention_purge(now=now, limit=limit))
        compacted = _attempt(failures, "supersede_compaction", self.run_supersede_compaction)
        orphans = _attempt(failures, "orphan_entities", lambda: self.run_orphan_entities(now=now, limit=limit))
        warnings = _attempt(
            failures, "provenance", lambda: self.check_provenance(project_root, now=now), default=()
        )
        return ForgettingSummary(
            expired_to_forgotten=expired,
            purged=purged,
            compacted_links=compacted,
            orphan_entities_removed=orphans,
            consistency_warnings=tuple(warnings),
            failures=tuple(failures),
        )


def _attempt(failures: list[str], name: str, task, default: Any = 0) -> Any:
    try:
        return task()
    except Exception as exc:  # 维护侧失败不阻塞其他任务，交给 failures 上报
        failures.append(f"{name}: {type(exc).__name__}: {exc}")
        return default


def _skill_files(label: str, root: Path) -> list[tuple[str, Path]]:
    if not root.is_dir():
        return []
    return [
        (f"{label}:{directory.name}", directory / "SKILL.md")
        for directory in sorted(root.iterdir(), key=lambda item: item.name)
        if directory.is_dir()
        and not directory.name.startswith(".")
        and (directory / "SKILL.md").is_file()
    ]


def _scope_of_row(row: Any) -> Scope:
    return Scope.from_columns(
        row["tenant_id"], row["user_id"], row["agent_id"], row["project_id"]
    )


def _json_list(text: str | None) -> list[str]:
    import json

    try:
        return [str(item) for item in json.loads(text or "[]")]
    except (json.JSONDecodeError, TypeError):
        return []
