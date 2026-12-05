"""§6.8 维护任务调度。

| 任务           | 频率     | 说明                                   |
| :------------- | :------- | :------------------------------------- |
| 审批超时检查   | 每小时   | 超过 expires_at 的 pending 转 timeout   |
| 一致性校验     | 每 7 天  | 全量扫描，生成报告/废弃标记             |
| 源记忆变更监听 | 事件驱动 | 由写入路径触发（本模块不轮询）          |
| 废弃清理提醒   | 每 30 天 | 列出废弃超过 60 天的 Skill              |
| 遗忘五任务     | 每日     | 过期转软删 / 保留期清除 / 取代链压缩 / 孤实体清理 / 溯源告警（§2.4） |

所有任务都可手动触发，调度器**不持久化任务历史**，只维护当前待决事项（§6.8）。
频率由外部 cron / 事件循环驱动，本类不内置定时器。

遗忘五任务各自可独立调用，也能一次性跑（``run_forgetting``）；其中任何一个失败都只会
记进 ``ForgettingSummary.failures``，不影响其余任务，也不会让 ``run_all`` 整轮失败。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ams.config import Config
from ams.maintenance.consistency import ConsistencyChecker, ConsistencyReport
from ams.maintenance.forgetting import ForgettingMaintainer, ForgettingSummary
from ams.skills.paths import skills_root
from ams.skills.pending import ApprovalStore
from ams.storage.db import Database

# §6.8 表格给出的提醒阈值；config.deprecation_retention_days 是"允许物理删除"的天数。
REMINDER_DAYS = 60


@dataclass(frozen=True, slots=True)
class MaintenanceSummary:
    expired_approvals: int = 0
    evicted_links: int = 0
    consistency: tuple[ConsistencyReport, ...] = ()
    deprecation_reminders: tuple[str, ...] = ()
    forgetting: ForgettingSummary = field(default_factory=ForgettingSummary)

    @property
    def inconsistent(self) -> tuple[ConsistencyReport, ...]:
        return tuple(report for report in self.consistency if not report.ok)


@dataclass(slots=True)
class Scheduler:
    db: Database
    config: Config
    checker: ConsistencyChecker | None = None
    approvals: ApprovalStore | None = None
    forgetting: ForgettingMaintainer | None = None
    summary: MaintenanceSummary = field(default_factory=MaintenanceSummary)

    def __post_init__(self) -> None:
        self.checker = self.checker or ConsistencyChecker(self.db, self.config)
        self.approvals = self.approvals or ApprovalStore(self.config, self.db)
        self.forgetting = self.forgetting or ForgettingMaintainer(self.db, self.config)

    # ------------------------------------------------------------ 单项任务

    def run_approval_timeout(self, *, force: bool = False) -> int:
        """把过期未决草稿转 timeout（不是 rejected，见 E1）。"""
        assert self.approvals is not None
        return len(self.approvals.expire(force=force))

    def run_consistency(self, project_root: str | Path | None = None) -> tuple[ConsistencyReport, ...]:
        assert self.checker is not None
        return tuple(self.checker.check_all(project_root))

    def run_deprecation_reminder(self, *, now: datetime | None = None, days: int = REMINDER_DAYS) -> tuple[str, ...]:
        """列出废弃超过 ``days`` 天的 Skill（只提醒，不删除：§6.4 物理删除须用户显式触发）。"""
        moment = now or datetime.now(timezone.utc)
        cutoff = moment - timedelta(days=days)
        root = skills_root(self.config)
        if not root.is_dir():
            return ()
        stale: list[str] = []
        for directory in sorted(root.iterdir(), key=lambda item: item.name):
            if not directory.is_dir() or directory.name.startswith("."):
                continue
            path = directory / "SKILL.md"
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            if "status: deprecated" not in text:
                continue
            modified = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            if modified <= cutoff:
                stale.append(directory.name)
        return tuple(stale)

    def run_entity_eviction(self, limit: int = 50) -> int:
        """执行实体链接容量淘汰（§4.5.4、B4：写入只打标记，淘汰在此完成）。"""
        from ams.entities.store import EntityStore

        rows = self.db.query(
            "SELECT id FROM entities WHERE truncated_pending = 1 LIMIT ?", (limit,)
        )
        store = EntityStore(self.db, self.config)
        removed = 0
        for row in rows:
            removed += store.evict_overflow(row["id"])
        return removed

    # ------------------------------------------------------------ 遗忘五任务

    def run_expiry(self, *, now: str | None = None, limit: int = 500) -> int:
        """过期清理：转软删除而非直接删除，给用户留恢复窗口。"""
        assert self.forgetting is not None
        return self.forgetting.run_expiry(now=now, limit=limit)

    def run_retention_purge(self, *, now: str | None = None, limit: int = 500) -> int:
        """保留期清理：物理清除过期软删除；隐私请求的保留期为零，当次即清。"""
        assert self.forgetting is not None
        return self.forgetting.run_retention_purge(now=now, limit=limit)

    def run_supersede_compaction(self) -> int:
        """取代链压缩：A→B、B→C 压成 A→C。"""
        assert self.forgetting is not None
        return self.forgetting.run_supersede_compaction()

    def run_orphan_entities(self, *, now: str | None = None, limit: int = 500) -> int:
        """孤实体清理：无有效链接、无已遗忘链接、且超过孤实体保留期。"""
        assert self.forgetting is not None
        return self.forgetting.run_orphan_entities(now=now, limit=limit)

    def run_provenance_check(
        self, project_root: str | Path | None = None, *, now: str | None = None
    ) -> tuple[str, ...]:
        """溯源一致性：溯源全部已遗忘时告警，不级联删除。"""
        assert self.forgetting is not None
        return self.forgetting.check_provenance(project_root, now=now)

    def run_forgetting(
        self,
        project_root: str | Path | None = None,
        *,
        now: str | None = None,
        limit: int = 500,
    ) -> ForgettingSummary:
        assert self.forgetting is not None
        return self.forgetting.run_all(project_root, now=now, limit=limit)

    # ------------------------------------------------------------ 组合

    def run_all(self, project_root: str | Path | None = None, *, force_timeout: bool = False) -> MaintenanceSummary:
        summary = MaintenanceSummary(
            expired_approvals=self.run_approval_timeout(force=force_timeout),
            evicted_links=self.run_entity_eviction(),
            consistency=self.run_consistency(project_root),
            deprecation_reminders=self.run_deprecation_reminder(),
            forgetting=self.run_forgetting(project_root),
        )
        self.summary = summary
        return summary
