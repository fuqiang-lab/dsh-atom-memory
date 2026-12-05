"""任务上下文（说明书组 C 裁决 C4）。

由 Agent 运行时在任务结束时构造并传入：记忆系统看不到完整执行上下文，
因此**不自行判定成败**，``outcome`` 一律以调用方传入为准。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Outcome = Literal["success", "failure", "partial"]
OUTCOMES: tuple[str, ...] = ("success", "failure", "partial")


@dataclass(frozen=True, slots=True)
class ToolCall:
    """执行轨迹中的一次工具调用。"""

    name: str
    arguments: dict | None = None
    result: str | None = None


@dataclass(frozen=True, slots=True)
class TaskContext:
    task_id: str
    task_type: str
    description: str
    outcome: Outcome
    trace: tuple[ToolCall, ...] = ()
    error_summary: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.outcome not in OUTCOMES:
            raise ValueError(f"outcome 必须是 {OUTCOMES} 之一，收到 {self.outcome!r}")
        if not self.task_type.strip():
            raise ValueError("task_type 不得为空")

    def render(self) -> str:
        """渲染成提示词文本：任务类型 + 目标 + 轨迹 + 结果。"""
        lines = [
            f"任务类型：{self.task_type}",
            f"任务目标：{self.description}",
            f"执行结果：{self.outcome}",
        ]
        if self.error_summary:
            lines.append(f"错误摘要：{self.error_summary}")
        if self.trace:
            lines.append("执行轨迹：")
            for index, call in enumerate(self.trace, start=1):
                detail = f"- {index}. {call.name}"
                if call.arguments:
                    detail += f" 参数={call.arguments}"
                if call.result:
                    detail += f" 结果={call.result}"
                lines.append(detail)
        return "\n".join(lines)
