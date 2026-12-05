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
from pathlib import Path
from typing import Any, Iterable

from ams.config import Config
from ams.embeddings import EmbeddingProvider, embed_one, entity_text
from ams.entities.linker import EntityLinker
from ams.entities.store import EntityStore
from ams.injection import InjectionBlock, build_injection
from ams.lessons.context import TaskContext, ToolCall
from ams.lessons.writer import LessonWriter, LessonWriteResult
from ams.llm.provider import SideLLM
from ams.maintenance.consistency import ConsistencyChecker, ConsistencyReport
from ams.maintenance.scheduler import MaintenanceSummary, Scheduler
from ams.memories.procedural import ProceduralWriter, ProceduralWriteResult
from ams.memories.store import MemoryRecord, MemoryStore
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
    TaskOutcome,
    Worker,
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
            )

        def handle_lesson(payload: dict[str, Any]) -> None:
            self.lessons.add_lesson(
                _context_from_payload(payload),
                Scope.from_dict(payload["scope"]),
                payload.get("project_root"),
            )

        def handle_procedural(payload: dict[str, Any]) -> None:
            self.procedures.add_procedural(
                payload["trace"],
                Scope.from_dict(payload["scope"]),
                success=payload.get("success", True),
                store_failed=payload.get("store_failed", False),
                task_type=payload.get("task_type"),
            )

        return Worker(
            self.queue,
            {
                TASK_ADD_FACT: handle_fact,
                TASK_ADD_LESSON: handle_lesson,
                TASK_ADD_PROCEDURAL: handle_procedural,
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
    ) -> WriteReceipt:
        if background:
            return WriteReceipt(task_id=enqueue_fact(self.queue, messages, scope, attributed_to))
        result: FactWriteResult = self.facts.write(messages, scope, attributed_to)
        return WriteReceipt(ids=tuple(result.memory_ids), result=result)

    def add_lesson(
        self,
        task_context: TaskContext,
        scope: Scope,
        project_root: str | Path | None = None,
        *,
        background: bool = False,
    ) -> WriteReceipt:
        if background:
            return WriteReceipt(task_id=enqueue_lesson(self.queue, task_context, scope, project_root))
        result: LessonWriteResult = self.lessons.add_lesson(task_context, scope, project_root)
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
        )

    def inject(
        self,
        query: str,
        scope: Scope,
        budget: int | None = None,
        project_root: str | Path | None = None,
    ) -> InjectionBlock:
        return build_injection(self.search(query, scope, budget, project_root), self.config)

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

    # ------------------------------------------------------------ 记忆读取与异步

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        return self.memories.get(memory_id)

    def delete_memory(self, memory_id: str) -> bool:
        return self.memories.delete(memory_id)

    def replay_tasks(self) -> int:
        return self.queue.replay()

    def process_tasks(self, max_tasks: int = 100) -> list[TaskOutcome]:
        return self.worker.drain(max_tasks)

    def queue_depth(self) -> dict[str, int]:
        return self.queue.depth()

    # ------------------------------------------------------------ §6.8 维护任务

    def run_maintenance(
        self, project_root: str | Path | None = None, *, force_timeout: bool = False
    ) -> MaintenanceSummary:
        return self.scheduler.run_all(project_root, force_timeout=force_timeout)

    def rebuild_vector_index(self) -> dict[str, int]:
        from ams.storage import vec_index

        return vec_index.rebuild(self.db, self.config)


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
