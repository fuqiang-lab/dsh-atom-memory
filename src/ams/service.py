"""统一门面：说明书 §10 的全部接口。

组装关系（内部）::

    Ams
     ├ 写入  FactWriter / LessonWriter / ProceduralWriter
     ├ 检索  retrieval.search（四路 + RRF + 预算）+ injection.build_injection
     ├ 审批  ApprovalStore / SkillSolidifier
     ├ 维护  SkillUpdater / SkillLifecycle / ConsistencyChecker / Scheduler
     └ 异步  TaskQueue + Worker

本模块**不**做任何 LLM 调用决策：旁路 LLM 与嵌入模型都由调用方注入，
门面只保证"哪个调用点用哪个模型"的接线正确（§9.1.3）。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from ams.clock import utc_now
from ams.config import Config
from ams.embeddings import EmbeddingProvider, embed_one, embed_texts, entity_text, memory_text
from ams.entities.linker import EntityLinker
from ams.entities.store import EntityStore
from ams.injection import InjectionBlock, build_injection, injected_memory_ids
from ams.lessons.context import TaskContext, ToolCall
from ams.lessons.writer import LessonWriter, LessonWriteResult
from ams.llm.provider import SideLLM
from ams.maintenance.consistency import ConsistencyChecker, ConsistencyReport
from ams.maintenance.forgetting import ForgettingSummary
from ams.maintenance.scheduler import MaintenanceSummary, Scheduler
from ams.management import Management
from ams.memories.procedural import ProceduralWriter, ProceduralWriteResult
from ams.memories.store import (
    BatchForgetOutcome,
    ForgetOutcome,
    MemoryRecord,
    MemoryStore,
)
from ams.memories.writer import FactWriteResult, FactWriter
from ams.queue import TaskQueue
from ams.retrieval import Bm25Index, SearchResult
from ams.retrieval import search as retrieval_search
from ams.scope import Scope
from ams.skills.lifecycle import LifecycleOutcome, SkillLifecycle
from ams.skills.pending import ApprovalRequest, ApprovalStore
from ams.skills.solidify import ApprovalCallback, SkillSolidifier, SolidifyOutcome
from ams.skills.update import SkillUpdater, UpdateOutcome
from ams.storage.db import Database
from ams.worker import (
    TASK_ADD_FACT,
    TASK_ADD_LESSON,
    TASK_ADD_PROCEDURAL,
    TASK_RECORD_ACCESS,
    TaskOutcome,
    Worker,
    enqueue_access_recording,
    enqueue_fact,
    enqueue_lesson,
    enqueue_procedural,
)


@dataclass(frozen=True, slots=True)
class WriteReceipt:
    """异步写入的回执：``task_id`` 非空表示已入队，``ids`` 非空表示同步完成。"""

    task_id: int | None = None
    ids: tuple[str, ...] = ()
    result: Any = None


class Ams:
    def __init__(
        self,
        config: Config,
        side_llm: SideLLM,
        embeddings: EmbeddingProvider,
        *,
        query_models: Any = None,
        callback: ApprovalCallback | None = None,
        database: Database | None = None,
    ) -> None:
        self.config = config
        self.side_llm = side_llm
        self.embeddings = embeddings
        self.query_models = query_models
        self.callback = callback
        self._owns_db = database is None
        self.db = database or Database(config).open()

        store = MemoryStore(self.db, config)
        entities = EntityStore(self.db, config)
        linker = EntityLinker(self.db, config, side_llm, embeddings, entities)

        self.memories = store
        self.entities = entities
        self.linker = linker
        self.facts = FactWriter(self.db, config, side_llm, embeddings, linker, store)
        self.lessons = LessonWriter(self.db, config, side_llm, embeddings, linker, store)
        self.procedures = ProceduralWriter(self.db, config, side_llm, embeddings, store)

        self.approvals = ApprovalStore(config, self.db)
        self.solidifier = SkillSolidifier(self.db, config, side_llm, self.approvals, callback, store)
        self.updater = SkillUpdater(self.db, config, side_llm, self.approvals, callback)
        self.lifecycle = SkillLifecycle(self.db, config, self.approvals, callback)
        self.checker = ConsistencyChecker(self.db, config, side_llm)
        self.scheduler = Scheduler(self.db, config, self.checker, self.approvals)

        # §11 #12：启动时从 .pending/ 重建审批索引，重启不丢待决状态
        self.approvals.sync_from_files()

        self.queue = TaskQueue(self.db)
        self.bm25 = Bm25Index(config)
        self.worker = self._build_worker()
        self._last_drain_at: datetime | None = None
        # DSH 记忆插件设置页的管理接口，首次使用才创建（§13.4–§13.6）。
        self._management: Management | None = None

    # ------------------------------------------------------------ 生命周期

    def close(self) -> None:
        if self._owns_db:
            self.db.close()

    def __enter__(self) -> "Ams":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def configure(self, **overrides: Any) -> "Ams":
        """§10.6：返回带新配置的实例（共享同一个数据库连接）。"""
        return Ams(
            self.config.with_overrides(**overrides),
            self.side_llm,
            self.embeddings,
            query_models=self.query_models,
            callback=self.callback,
            database=self.db,
        )

    def _build_worker(self) -> Worker:
        def handle_fact(payload: dict[str, Any]) -> None:
            self.facts.write(
                payload["messages"],
                Scope.from_dict(payload["scope"]),
                payload.get("attributed_to", "user"),
                payload.get("source", "auto"),
            )

        def handle_lesson(payload: dict[str, Any]) -> None:
            self.lessons.add_lesson(
                _context_from_payload(payload),
                Scope.from_dict(payload["scope"]),
                payload.get("project_root"),
                source=payload.get("source", "auto"),
            )

        def handle_procedural(payload: dict[str, Any]) -> None:
            self.procedures.add_procedural(
                payload["trace"],
                Scope.from_dict(payload["scope"]),
                success=payload.get("success", True),
                store_failed=payload.get("store_failed", False),
                task_type=payload.get("task_type"),
            )

        def handle_record_access(payload: dict[str, Any]) -> None:
            self.memories.record_access(
                payload.get("memory_ids") or (), now=payload.get("now")
            )

        return Worker(
            self.queue,
            {
                TASK_ADD_FACT: handle_fact,
                TASK_ADD_LESSON: handle_lesson,
                TASK_ADD_PROCEDURAL: handle_procedural,
                TASK_RECORD_ACCESS: handle_record_access,
            },
        )

    # ------------------------------------------------------------ §10.1 写入

    def add_fact(
        self,
        messages: Any,
        scope: Scope,
        attributed_to: str = "user",
        *,
        background: bool = False,
        source: str = "auto",
    ) -> WriteReceipt:
        """写入原子事实。

        ``source='manual'`` 表示"用户显式要求记住"，只有这种记忆不会被自动取代；
        默认 ``auto``（系统抽取），Agent 运行时判定为人工写入时必须显式传入。
        """
        if background:
            return WriteReceipt(
                task_id=enqueue_fact(self.queue, messages, scope, attributed_to, source)
            )
        result: FactWriteResult = self.facts.write(messages, scope, attributed_to, source)
        return WriteReceipt(ids=tuple(result.memory_ids), result=result)

    def add_facts(
        self,
        facts: Iterable[str],
        scope: Scope,
        attributed_to: str = "user",
        *,
        source: str = "auto",
    ) -> WriteReceipt:
        """写入**已抽取**的成品原子事实（跳过旁路 LLM 抽取）。

        供那些自己完成抽取的宿主使用：DSH 插件默认用会话模型抽取事实，再把
        结果交给 AMS 落库。与 :meth:`add_fact` 的差别只有"谁来抽取"，去重、
        编码、实体链接与 supersede 判定完全一致。
        """
        result: FactWriteResult = self.facts.write_facts(
            facts, scope, attributed_to, source
        )
        return WriteReceipt(ids=tuple(result.memory_ids), result=result)

    def add_lesson(
        self,
        task_context: TaskContext,
        scope: Scope,
        project_root: str | Path | None = None,
        *,
        background: bool = False,
        source: str = "auto",
    ) -> WriteReceipt:
        if background:
            return WriteReceipt(
                task_id=enqueue_lesson(self.queue, task_context, scope, project_root, source)
            )
        result: LessonWriteResult = self.lessons.add_lesson(
            task_context, scope, project_root, source=source
        )
        identifier = result.memory_id or (str(result.path) if result.path else None)
        return WriteReceipt(ids=(identifier,) if identifier else (), result=result)

    def add_procedural(
        self,
        trace: Iterable[Any] | TaskContext,
        scope: Scope,
        success: bool = True,
        *,
        background: bool = False,
    ) -> WriteReceipt:
        if background:
            return WriteReceipt(
                task_id=enqueue_procedural(
                    self.queue,
                    trace.trace if isinstance(trace, TaskContext) else trace,
                    scope,
                    success=success,
                    task_type=trace.task_type if isinstance(trace, TaskContext) else None,
                )
            )
        result: ProceduralWriteResult = self.procedures.add_procedural(trace, scope, success)
        return WriteReceipt(ids=(result.memory_id,) if result.memory_id else (), result=result)

    def record_procedural_outcome(self, memory_id: str, success: bool) -> bool:
        """§10 新增接口：任务结束后回写复用结果（C2）。"""
        return self.procedures.record_outcome(memory_id, success)

    def solidify_procedural(
        self, memory_id: str, scope: Scope, project_root: str | Path | None = None
    ) -> SolidifyOutcome:
        return self.solidifier.solidify_procedural(memory_id, scope, project_root)

    # ------------------------------------------------------------ §10.2 检索

    def search(
        self,
        query: str,
        scope: Scope,
        budget: int | None = None,
        project_root: str | Path | None = None,
        top_n: int | None = None,
        *,
        include_forgotten: bool = False,
    ) -> SearchResult:
        return retrieval_search(
            db=self.db,
            config=self.config,
            embeddings=self.embeddings,
            scope=scope,
            query=query,
            project_root=project_root,
            query_models=self.query_models,
            bm25_index=self.bm25,
            budget=budget,
            top_n=top_n,
            include_forgotten=include_forgotten,
        )

    def inject(
        self,
        query: str,
        scope: Scope,
        budget: int | None = None,
        project_root: str | Path | None = None,
        *,
        include_forgotten: bool = False,
        record_access: bool = False,
    ) -> InjectionBlock:
        """构建注入块。**读路径默认不写库**。

        ``record_access=True`` 时把真正进入预算的记忆入队记一次访问（增量指令 §2.1），
        代价是宿主必须周期性调用 ``process_tasks()`` 才会落库——与 ``background=True``
        的写入任务同一个契约。需要即时生效就关掉它、改用 ``record_access(ids,
        background=False)``。
        """
        block = build_injection(
            self.search(
                query,
                scope,
                budget,
                project_root,
                include_forgotten=include_forgotten,
            ),
            self.config,
        )
        if record_access:
            self.record_access(injected_memory_ids(block))
        return block

    # ------------------------------------------------------------ §10.3 审批

    def resolve_approval(
        self,
        approval_id: str,
        decision: str,
        reason: str | None = None,
        *,
        approved_by: str = "user",
    ) -> ApprovalRequest:
        return self.solidifier.resolve_approval(approval_id, decision, reason, approved_by=approved_by)

    def check_approval(self, approval_id: str) -> ApprovalRequest:
        return self.solidifier.check_approval(approval_id)

    def list_pending_approvals(self) -> list[ApprovalRequest]:
        return self.approvals.list_pending()

    # ------------------------------------------------------------ §10.4 Skill 维护

    def update_skill(
        self,
        skill_name: str,
        scope_level: str,
        trigger: str = "manual",
        project_root: str | Path | None = None,
    ) -> UpdateOutcome:
        return self.updater.update_skill(skill_name, scope_level, trigger, project_root)  # type: ignore[arg-type]

    def deprecate_skill(
        self,
        skill_name: str,
        scope_level: str,
        reason: str | None = None,
        project_root: str | Path | None = None,
    ) -> LifecycleOutcome:
        return self.lifecycle.deprecate_skill(skill_name, scope_level, reason, project_root)

    def delete_skill(
        self,
        skill_name: str,
        scope_level: str,
        confirm: bool = False,
        project_root: str | Path | None = None,
    ) -> LifecycleOutcome:
        return self.lifecycle.delete_skill(skill_name, scope_level, confirm, project_root)

    def restore_skill(
        self, skill_name: str, scope_level: str, project_root: str | Path | None = None
    ) -> LifecycleOutcome:
        return self.lifecycle.restore_skill(skill_name, scope_level, project_root)

    def verify_consistency(
        self,
        skill_name: str | None = None,
        scope_level: str | None = None,
        project_root: str | Path | None = None,
    ) -> list[ConsistencyReport]:
        reports = self.checker.check_all(project_root)
        if skill_name is not None:
            reports = [report for report in reports if report.skill_name == skill_name]
        if scope_level is not None:
            reports = [report for report in reports if report.scope_level == scope_level]
        return list(reports)

    # ------------------------------------------------------------ §10.5 实体维护

    def cleanup_entity_links(self, entity_id: str) -> int:
        """手动触发悬空引用清理，返回移除条数。"""
        return self.entities.cleanup_links(entity_id)

    def reindex_entity(self, entity_id: str) -> bool:
        """重新生成实体向量（embedding 模型切换后的迁移入口）。"""
        record = self.entities.get(entity_id)
        if record is None:
            return False
        vector = embed_one(
            self.embeddings,
            entity_text(record.canonical_name, record.entity_type, self.config),
            self.config.embedding_dim,
            field="entity_vector",
        )
        return self.entities.set_vector(entity_id, vector)

    def reembed_all(self, *, batch_size: int = 64) -> dict[str, int]:
        """全库重算向量（换 embedding 模型 / 改维度后的迁移入口）。

        与 ``reindex_entity`` 同一口径——同一 provider、同一编码文本、同一维度，
        只是覆盖全部记忆与实体。写回走 ``memories.attach_vector`` /
        ``entities.set_vector``，因此 float32 BLOB 与 vec0 索引同步更新，不需要再
        单独 ``rebuild_vector_index``。

        记忆包含已取代/已过期/已软删的行：它们仍在库里、也能被恢复，向量必须与
        当前模型一致，否则恢复后的相似度是错的。返回各表重算条数。
        """
        size = max(1, int(batch_size))
        memories = [
            (str(row["id"]), str(row["data"]))
            for row in self.db.query("SELECT id, data FROM memories ORDER BY created_at, id")
        ]
        entities = [
            (str(row["id"]), str(row["canonical_name"]), str(row["entity_type"]))
            for row in self.db.query("SELECT id, canonical_name, entity_type FROM entities ORDER BY id")
        ]
        for start in range(0, len(memories), size):
            chunk = memories[start : start + size]
            vectors = embed_texts(
                self.embeddings,
                [memory_text(text, self.config) for _, text in chunk],
                self.config.embedding_dim,
                field="memory_vector",
            )
            for (memory_id, _), vector in zip(chunk, vectors):
                self.memories.attach_vector(memory_id, vector)
        for start in range(0, len(entities), size):
            chunk = entities[start : start + size]
            vectors = embed_texts(
                self.embeddings,
                [entity_text(name, entity_type, self.config) for _, name, entity_type in chunk],
                self.config.embedding_dim,
                field="entity_vector",
            )
            for (entity_id, _, _), vector in zip(chunk, vectors):
                self.entities.set_vector(entity_id, vector)
        return {"memories": len(memories), "entities": len(entities)}

    # ------------------------------------------------------------ 记忆读取与异步

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        return self.memories.get(memory_id)

    def record_access(self, memory_ids: Iterable[str], *, background: bool = True) -> int | None:
        """记录访问（衰减因子用），只对**进入注入预算**的记忆调用。

        - ``background=False``：同步单条 UPDATE，返回受影响行数。宿主自己决定何时写；
        - ``background=True``：入 ``task_queue``，返回任务 ID，需要宿主周期性调用
          ``process_tasks()``。队列里同类任务超过 ``access_record_queue_cap`` 时**跳过**
          （返回 ``None``）——队列没人驱动时宁可暂停记录，也不让写量无限增长。
        """
        ids = [str(memory_id) for memory_id in memory_ids]
        if not ids:
            return 0
        if not background:
            return self.memories.record_access(ids)
        if self.queue.pending_count(TASK_RECORD_ACCESS) >= self.config.access_record_queue_cap:
            return None
        return enqueue_access_recording(self.queue, ids)

    # ------------------------------------------------------------ §10 遗忘四形态

    def forget_memory(
        self,
        memory_id: str,
        scope: Scope,
        reason: str = "user",
        *,
        retention_days: int | None = None,
    ) -> ForgetOutcome:
        """单条软删除：默认不返回，保留期内可恢复，实体链接迁到"已遗忘"列表。

        ``reason='privacy'``（隐私请求）跳过保留期，维护任务下次直接物理清除。
        """
        return self.memories.soft_delete(
            memory_id, scope, reason=reason, retention_days=retention_days
        )

    def purge_memory(self, memory_id: str, scope: Scope, *, confirm: bool = False) -> ForgetOutcome:
        """单条硬删除：不可恢复，两个链接列表都清空。

        ``confirm`` 必须在后端校验——UI 确认拦不住脚本。
        """
        return self.memories.hard_delete(memory_id, scope, confirm=confirm)

    def restore_memory(self, memory_id: str, scope: Scope) -> ForgetOutcome:
        """恢复软删除：链接移回有效列表并恢复引用计数；已物理清除的记忆返回 ``not_found``。"""
        return self.memories.restore(memory_id, scope)

    def set_memory_expiry(
        self, memory_id: str, scope: Scope, expires_at: str | None
    ) -> ForgetOutcome:
        """设置/清除过期时间；``None`` 表示永不过期。不触碰实体链接。"""
        return self.memories.set_expiry(memory_id, scope, expires_at)

    def supersede_memory(
        self,
        memory_id: str,
        scope: Scope,
        *,
        by_memory_id: str,
        allow_manual: bool = False,
    ) -> ForgetOutcome:
        """用 ``by_memory_id`` 取代 ``memory_id``；``source='manual'`` 的记忆需 ``allow_manual=True``。"""
        return self.memories.supersede(
            memory_id, scope, by_memory_id=by_memory_id, allow_manual=allow_manual
        )

    def forget_scope(
        self,
        scope: Scope,
        *,
        reason: str = "user",
        memory_ids: Iterable[str] | None = None,
        memory_type: str | None = None,
        older_than: str | None = None,
        hard: bool = False,
        retention_days: int | None = None,
        confirm: bool = False,
    ) -> BatchForgetOutcome:
        """按作用域批量遗忘。

        影响行数超过 ``forget_batch_preview_threshold``（或 ``hard=True``）时，首次调用
        返回 ``status='preview'`` 且**不修改任何数据**，需带 ``confirm=True`` 再调一次。
        """
        return self.memories.batch_forget(
            scope,
            reason=reason,
            memory_ids=None if memory_ids is None else tuple(memory_ids),
            memory_type=memory_type,
            older_than=older_than,
            hard=hard,
            retention_days=retention_days,
            confirm=confirm,
        )

    def replay_tasks(self) -> int:
        return self.queue.replay()

    def drain_due(self, *, now: datetime | None = None) -> bool:
        """宿主循环问"该驱动队列了吗"，周期来自 ``config.task_drain_interval_s``。

        库内不内置定时器（§6.8），但"多久驱动一次"不该散落在宿主代码里，
        所以周期由配置声明、由这个判定执行。从未驱动过一律返回 ``True``。
        """
        if self._last_drain_at is None:
            return True
        moment = now or utc_now()
        return (moment - self._last_drain_at).total_seconds() >= self.config.task_drain_interval_s

    def process_tasks(self, max_tasks: int = 100) -> list[TaskOutcome]:
        outcomes = self.worker.drain(max_tasks)
        self._last_drain_at = utc_now()
        return outcomes

    def queue_depth(self) -> dict[str, int]:
        return self.queue.depth()

    # ------------------------------------------------------------ §6.8 维护任务

    def run_maintenance(
        self, project_root: str | Path | None = None, *, force_timeout: bool = False
    ) -> MaintenanceSummary:
        return self.scheduler.run_all(project_root, force_timeout=force_timeout)

    def run_forgetting_maintenance(
        self, project_root: str | Path | None = None, *, now: str | None = None
    ) -> ForgettingSummary:
        """单独跑遗忘五任务（过期转软删 / 保留期清除 / 取代链压缩 / 孤实体 / 溯源告警）。"""
        return self.scheduler.run_forgetting(project_root, now=now)

    def rebuild_vector_index(self) -> dict[str, int]:
        from ams.storage import vec_index

        return vec_index.rebuild(self.db, self.config)

    # ------------------------------------------------------------ §13.4–§13.6 管理接口
    #
    # DSH 记忆插件设置页所需、AMS 原设计没有的五个接口（插件说明书 §13.7「需新增」）。
    # 实现集中在 ams.management，门面只做委托；self.management 惰性创建，不影响既有实例。

    @property
    def management(self) -> Management:
        if self._management is None:
            self._management = Management(self)
        return self._management

    def list_memories(
        self,
        scope: Scope,
        *,
        page: int = 1,
        page_size: int = 20,
        query: str | None = None,
        memory_type: str | None = None,
        source: str | None = None,
        status: str | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
    ) -> dict[str, Any]:
        """分页浏览记忆（§13.4.1）：与相关性检索无关，按 created_at 倒序。"""
        return self.management.list_memories(
            scope,
            page=page,
            page_size=page_size,
            query=query,
            memory_type=memory_type,
            source=source,
            status=status,
            created_after=created_after,
            created_before=created_before,
        )

    def update_memory(self, memory_id: str, scope: Scope, new_data: str) -> dict[str, Any]:
        """编辑记忆（§13.4.3）：保留 ID 与 source，重算 hash / 向量 / 实体链接。"""
        return self.management.update_memory(memory_id, scope, new_data)

    def export_graph(
        self, scope: Scope, *, max_nodes: int = 200, min_edge_weight: int = 1
    ) -> dict[str, Any]:
        """实体共现图导出（§13.5.3）：一跳共现，节点上限 200。"""
        return self.management.export_graph(
            scope, max_nodes=max_nodes, min_edge_weight=min_edge_weight
        )

    def export_snapshot(self, scope: Scope, *, include_vectors: bool = True) -> bytes:
        """scope 级快照导出（§13.6.1），返回 UTF-8 JSON 字节。"""
        return self.management.export_snapshot(scope, include_vectors=include_vectors)

    def import_snapshot(
        self,
        snapshot_bytes: bytes,
        scope: Scope,
        *,
        mode: str,
        confirm: bool = False,
        on_progress: Any = None,
    ) -> dict[str, Any]:
        """快照导入（§13.6.2）：merge / replace；replace 必须 confirm=True。"""
        return self.management.import_snapshot(
            snapshot_bytes,
            scope,
            mode=mode,
            confirm=confirm,
            on_progress=on_progress,
        )


def _context_from_payload(payload: dict[str, Any]) -> TaskContext:
    return TaskContext(
        task_id=payload["task_id"],
        task_type=payload["task_type"],
        description=payload["description"],
        outcome=payload["outcome"],
        trace=tuple(
            ToolCall(name=call["name"], arguments=call.get("arguments"), result=call.get("result"))
            for call in payload.get("trace", ())
        ),
        error_summary=payload.get("error_summary"),
    )
