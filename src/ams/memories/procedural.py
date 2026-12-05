"""程序性记忆写入与命中回写（说明书 §5.1.5、组 C 裁决 C2/C3）。

    Agent 运行时任务结束
      ├ success  → add_procedural(trace, scope, success)   旁路 LLM 抽步骤 → memories
      └ 每次复用  → record_procedural_outcome(memory_id, success)
                     （检索路径**不回写**，避免每次查询都产生写放大）

两个计数决定 §5.3 能否触发固化：``hit_count`` 与 ``success_count``。
写入侧不预置命中数——刚生成的流程还没被复用，这也保证固化不会被一次性任务误触发。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from ams.config import Config
from ams.embeddings import EmbeddingProvider, embed_one, memory_text
from ams.errors import SchemaValidationError
from ams.lessons.context import TaskContext, ToolCall
from ams.llm.provider import SideLLM, call_side_llm, parse_json_payload
from ams.memories.store import MemoryStore, memory_hash
from ams.scope import Scope
from ams.storage.db import Database
from ams.text.tokenize import lemmatize

PROCEDURAL_MARKER = "程序性记忆抽取器"

PROCEDURAL_EXTRACTION_SYSTEM = """你是 Agent 记忆系统的程序性记忆抽取器。只输出 JSON。

任务：从一次任务的执行轨迹中抽出一条**可复用**的流程。

规则：
1. 只保留可执行的动作，合并重复的探索步骤；
2. 每步给出 action（做什么）与可选的 command（可执行的命令）；
3. 步骤顺序必须与轨迹中的实际有效顺序一致；
4. 丢弃只对本次任务成立的临时细节（临时文件名、随机 ID、一次性参数）；
5. description 用一句话概括这个流程的用途。

输出格式（严格）：
{"description": "部署容器化应用到 Kubernetes", "task_type": "deployment",
 "steps": [{"action": "构建镜像", "command": "docker build -t app:latest ."}],
 "tags": ["kubernetes", "deployment"]}"""


@dataclass(frozen=True, slots=True)
class ProceduralStep:
    order: int
    action: str
    command: str | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"order": self.order, "action": self.action}
        if self.command:
            payload["command"] = self.command
        return payload


@dataclass(frozen=True, slots=True)
class ProceduralDraft:
    description: str
    task_type: str
    steps: tuple[ProceduralStep, ...]
    tags: tuple[str, ...] = ()

    def canonical_text(self) -> str:
        """去重用的规范文本：只看步骤内容与顺序，描述措辞变化不算新流程。"""
        parts = []
        for step in self.steps:
            parts.append(f"{step.action}｜{step.command or ''}")
        return "\n".join(parts)


@dataclass(frozen=True, slots=True)
class ProceduralWriteResult:
    memory_id: str | None = None
    step_count: int = 0
    duplicate: bool = False
    skipped_reason: str | None = None


class ProceduralWriter:
    def __init__(
        self,
        db: Database,
        config: Config,
        side_llm: SideLLM,
        embeddings: EmbeddingProvider,
        store: MemoryStore | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self.side_llm = side_llm
        self.embeddings = embeddings
        self.store = store or MemoryStore(db, config)

    # ------------------------------------------------------------ 写入

    def add_procedural(
        self,
        trace: Iterable[Any] | TaskContext,
        scope: Scope,
        success: bool = True,
        *,
        store_failed: bool = False,
        task_type: str | None = None,
    ) -> ProceduralWriteResult:
        context = trace if isinstance(trace, TaskContext) else None
        if context is not None:
            success = context.outcome == "success"
            task_type = task_type or context.task_type
            calls: Sequence[Any] = context.trace
        else:
            calls = list(trace)

        if not success and not store_failed:
            # 失败的轨迹不是可复用流程；写进来只会污染 §5.3 的固化候选。
            return ProceduralWriteResult(skipped_reason="unsuccessful_trace")

        rendered = render_trace(calls)
        if not rendered.strip():
            return ProceduralWriteResult(skipped_reason="empty_trace")

        payload = call_side_llm(
            self.side_llm,
            system=PROCEDURAL_EXTRACTION_SYSTEM,
            user=rendered,
            timeout_ms=self.config.side_llm_timeout_ms,
            purpose="程序性记忆抽取",
        )
        if isinstance(payload, str):
            payload = parse_json_payload(payload, purpose="程序性记忆抽取")
        draft = parse_procedural(payload, task_type=task_type)

        canonical = draft.canonical_text()
        data_hash = memory_hash(canonical)
        if self.store.find_by_hash(scope, data_hash) is not None:
            return ProceduralWriteResult(step_count=len(draft.steps), duplicate=True)

        vector = embed_one(
            self.embeddings,
            memory_text(draft.description, self.config),
            self.config.embedding_dim,
            field="procedural_vector",
        )
        memory_id = self.store.insert_procedural(
            scope=scope,
            data=draft.description,
            text_lemmatized=lemmatize(draft.description),
            data_hash=data_hash,
            vector=vector,
            task_type=draft.task_type,
            steps=[step.to_payload() for step in draft.steps],
            tags=draft.tags,
            outcome="success" if success else "failure",
        )
        if memory_id is None:  # 并发写入抢先落库
            return ProceduralWriteResult(step_count=len(draft.steps), duplicate=True)
        return ProceduralWriteResult(memory_id=memory_id, step_count=len(draft.steps))

    # ------------------------------------------------------------ 命中回写

    def record_outcome(self, memory_id: str, success: bool) -> bool:
        """§10 新增接口：任务结束后回写一次复用结果（C2）。"""
        return self.store.record_procedural_outcome(memory_id, success)


# ------------------------------------------------------------------ 解析

def parse_procedural(payload: Any, *, task_type: str | None = None) -> ProceduralDraft:
    if not isinstance(payload, Mapping):
        raise SchemaValidationError(
            "程序性记忆返回值必须是对象", got=type(payload).__name__
        )
    raw_steps = payload.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise SchemaValidationError("程序性记忆必须包含非空 steps 数组")

    steps: list[ProceduralStep] = []
    for index, item in enumerate(raw_steps, start=1):
        action, command = _split_step(item)
        if not action:
            raise SchemaValidationError(f"第 {index} 步缺少 action")
        # 顺序一律按数组次序重编号：LLM 给的 order 不可信，也不该产生空洞
        steps.append(ProceduralStep(order=index, action=action, command=command))

    description = str(payload.get("description") or "").strip()
    if not description:
        description = " / ".join(step.action for step in steps[:3])
    tags = tuple(str(tag).strip() for tag in (payload.get("tags") or ()) if str(tag).strip())
    resolved_type = str(payload.get("task_type") or task_type or "general").strip() or "general"
    return ProceduralDraft(
        description=description[:200],
        task_type=resolved_type,
        steps=tuple(steps),
        tags=tags,
    )


def _split_step(item: Any) -> tuple[str, str | None]:
    if isinstance(item, str):
        return " ".join(item.split()), None
    if not isinstance(item, Mapping):
        raise SchemaValidationError("步骤必须是对象或字符串", got=type(item).__name__)
    action = " ".join(str(item.get("action") or item.get("step") or "").split())
    command = item.get("command")
    command_text = " ".join(str(command).split()) if command else None
    return action, command_text or None


def render_trace(calls: Iterable[Any]) -> str:
    """把执行轨迹渲染成提示词文本。"""
    lines: list[str] = []
    for index, call in enumerate(calls, start=1):
        if isinstance(call, ToolCall):
            name, arguments, result = call.name, call.arguments, call.result
        elif isinstance(call, Mapping):
            name = call.get("name") or call.get("tool") or "tool"
            arguments = call.get("arguments") or call.get("args")
            result = call.get("result")
        else:
            name, arguments, result = str(call), None, None

        line = f"{index}. 工具：{name}"
        if arguments:
            line += f" 参数：{json.dumps(arguments, ensure_ascii=False)}"
        if result:
            line += f" 结果：{str(result)[:200]}"
        lines.append(line)
    return "\n".join(lines)
