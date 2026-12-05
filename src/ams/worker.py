"""待办队列的执行器（说明书 §10.1 的"异步执行"、A2）。

``Worker`` 只做三件事：领取任务、调用注册的 handler、按结果删除或退避重排。
业务逻辑都在 handler 里，因此写入管道可以被同步调用（测试、脚本）也可以被
worker 调用（服务运行），不需要两套代码。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from ams.config import Config
from ams.errors import LLMUnavailableError
from ams.queue import TaskQueue
from ams.storage.db import Database

TASK_ADD_FACT = "add_fact"
TASK_ADD_LESSON = "add_lesson"
TASK_ADD_PROCEDURAL = "add_procedural"
TASK_RECORD_ACCESS = "record_access"

Handler = Callable[[dict[str, Any]], None]


@dataclass(frozen=True, slots=True)
class TaskOutcome:
    task_id: int
    task_type: str
    ok: bool
    retry_scheduled: bool = False
    error: str | None = None


class Worker:
    def __init__(
        self,
        queue: TaskQueue,
        handlers: Mapping[str, Handler] | None = None,
        *,
        retry_after_s: int = 60,
    ) -> None:
        self.queue = queue
        self.handlers: dict[str, Handler] = dict(handlers or {})
        self.retry_after_s = retry_after_s

    def register(self, task_type: str, handler: Handler) -> None:
        self.handlers[task_type] = handler

    def run_once(self, limit: int = 1) -> list[TaskOutcome]:
        outcomes: list[TaskOutcome] = []
        for task in self.queue.claim(limit):
            handler = self.handlers.get(task.task_type)
            if handler is None:
                # 未知任务类型不属于暂时故障，直接清理，避免堵住队列
                self.queue.complete(task.id)
                outcomes.append(
                    TaskOutcome(task.id, task.task_type, ok=False, error="unknown_task_type")
                )
                continue
            try:
                handler(task.payload)
            except Exception as exc:  # handler 的异常不该打死 worker 循环
                scheduled = self.queue.fail(task.id, _describe(exc), retry_after_s=self.retry_after_s)
                outcomes.append(
                    TaskOutcome(
                        task.id,
                        task.task_type,
                        ok=False,
                        retry_scheduled=scheduled,
                        error=_describe(exc),
                    )
                )
            else:
                self.queue.complete(task.id)
                outcomes.append(TaskOutcome(task.id, task.task_type, ok=True))
        return outcomes

    def drain(self, max_tasks: int = 100) -> list[TaskOutcome]:
        outcomes: list[TaskOutcome] = []
        while len(outcomes) < max_tasks and self.queue.pending_count() > 0:
            batch = self.run_once(limit=min(10, max_tasks - len(outcomes)))
            if not batch:
                break
            outcomes.extend(batch)
            if all(not outcome.ok for outcome in batch):
                break  # 全部失败：避免在同一个退避周期里空转
        return outcomes


def enqueue_fact(
    queue: TaskQueue,
    messages: Any,
    scope: Any,
    attributed_to: str = "user",
    source: str = "auto",
) -> int:
    """§10.1 ``add_fact`` 的异步入口：入队后由 worker 执行。"""
    return queue.enqueue(
        TASK_ADD_FACT,
        {
            "messages": messages,
            "scope": scope.as_dict(),
            "attributed_to": attributed_to,
            "source": source,
        },
    )


def enqueue_lesson(
    queue: TaskQueue,
    context: Any,
    scope: Any,
    project_root: Any = None,
    source: str = "auto",
) -> int:
    """§10.1 ``add_lesson`` 的异步入口。"""
    payload = {
        "task_id": context.task_id,
        "task_type": context.task_type,
        "description": context.description,
        "outcome": context.outcome,
        "error_summary": context.error_summary,
        "trace": [
            {"name": call.name, "arguments": call.arguments, "result": call.result}
            for call in context.trace
        ],
        "scope": scope.as_dict(),
        "project_root": str(project_root) if project_root is not None else None,
        "source": source,
    }
    return queue.enqueue(TASK_ADD_LESSON, payload)


def enqueue_procedural(
    queue: TaskQueue, trace: Any, scope: Any, *, success: bool = True, task_type: str | None = None
) -> int:
    """§5.1.5 ``add_procedural`` 的异步入口。"""
    payload = {
        "trace": [
            {"name": call.name, "arguments": call.arguments, "result": call.result}
            if hasattr(call, "name")
            else call
            for call in trace
        ],
        "scope": scope.as_dict(),
        "success": success,
        "task_type": task_type,
    }
    return queue.enqueue(TASK_ADD_PROCEDURAL, payload)


def enqueue_access_recording(
    queue: TaskQueue, memory_ids: Iterable[str], *, now: str | None = None
) -> int | None:
    """访问记录的异步入口（增量指令 §2.1：异步、不阻塞检索返回）。

    库内没有后台线程，所以"异步"= 入队后立刻返回，真正的自增发生在宿主调用
    ``process_tasks()`` 时。相对以"天"为单位的半衰期，延迟几秒完全无害。
    """
    ids = [str(memory_id) for memory_id in memory_ids]
    if not ids:
        return None
    return queue.enqueue(TASK_RECORD_ACCESS, {"memory_ids": ids, "now": now})


def _describe(exc: BaseException) -> str:
    if isinstance(exc, LLMUnavailableError):
        return f"llm_unavailable: {exc}"
    return f"{type(exc).__name__}: {exc}"


def default_worker(
    db: Database,
    config: Config,
    side_llm: Any,
    embeddings: Any,
    *,
    retry_after_s: int = 60,
) -> Worker:
    """装配写入通道的三个 handler（§5.1 / §5.1.5 / §5.2）。"""
    from ams.lessons.context import TaskContext, ToolCall
    from ams.lessons.writer import LessonWriter
    from ams.memories.procedural import ProceduralWriter
    from ams.memories.store import MemoryStore
    from ams.memories.writer import FactWriter
    from ams.scope import Scope

    fact_writer = FactWriter(db, config, side_llm, embeddings)
    lesson_writer = LessonWriter(db, config, side_llm, embeddings)
    procedural_writer = ProceduralWriter(db, config, side_llm, embeddings)

    def handle_add_fact(payload: dict[str, Any]) -> None:
        fact_writer.write(
            payload["messages"],
            Scope.from_dict(payload["scope"]),
            payload.get("attributed_to", "user"),
            payload.get("source", "auto"),
        )

    def handle_add_lesson(payload: dict[str, Any]) -> None:
        context = TaskContext(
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
        lesson_writer.add_lesson(
            context,
            Scope.from_dict(payload["scope"]),
            payload.get("project_root"),
            source=payload.get("source", "auto"),
        )

    def handle_add_procedural(payload: dict[str, Any]) -> None:
        procedural_writer.add_procedural(
            payload["trace"],
            Scope.from_dict(payload["scope"]),
            success=payload.get("success", True),
            store_failed=payload.get("store_failed", False),
            task_type=payload.get("task_type"),
        )

    def handle_record_access(payload: dict[str, Any]) -> None:
        MemoryStore(db, config).record_access(payload.get("memory_ids") or (), now=payload.get("now"))

    return Worker(
        TaskQueue(db),
        {
            TASK_ADD_FACT: handle_add_fact,
            TASK_ADD_LESSON: handle_add_lesson,
            TASK_ADD_PROCEDURAL: handle_add_procedural,
            TASK_RECORD_ACCESS: handle_record_access,
        },
        retry_after_s=retry_after_s,
    )
