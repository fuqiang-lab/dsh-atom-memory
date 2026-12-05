"""LLM 适配层（说明书 §9.1、§9.1.3 硬约束）。

库只依赖 Protocol，不关心 HTTP / SDK / 传输方式：
- ``SideLLM``：旁路 LLM，承担全部写入与维护侧调用；
- 查询侧轻量模型（NER / 分类器）在 §7 的检索实现里单独接入。

§9.1.3 硬约束第 1、2 条由构造期校验兜底：``side_llm_endpoint`` 不得与会话 LLM 端点相同
（见 ``Config.validate``），提示词由本包独立维护，不复用会话 LLM 的系统提示词。
"""

from __future__ import annotations

import json
from typing import Any, Protocol, runtime_checkable

from ams.errors import LLMUnavailableError, SchemaValidationError


@runtime_checkable
class SideLLM(Protocol):
    """旁路 LLM 的最小接口：一次性返回结构化 JSON。"""

    def complete_json(self, *, system: str, user: str, timeout_ms: int) -> Any:
        """返回已解析的 JSON 对象。不可用/超时抛 LLMUnavailableError。"""
        ...


def parse_json_payload(raw: str, *, purpose: str) -> Any:
    """容忍 ```json 围栏与前后空白的 JSON 解析。"""
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(
            f"{purpose} 返回的不是合法 JSON", raw=text[:200], error=str(exc)
        ) from exc


def require_json_object(payload: Any, *, purpose: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise SchemaValidationError(f"{purpose} 返回的 JSON 顶层必须是对象", got=type(payload).__name__)
    return payload


def call_side_llm(llm: SideLLM, *, system: str, user: str, timeout_ms: int, purpose: str) -> Any:
    """统一旁路调用入口：把传输层异常归一为 LLMUnavailableError。"""
    try:
        return llm.complete_json(system=system, user=user, timeout_ms=timeout_ms)
    except LLMUnavailableError:
        raise
    except Exception as exc:  # 适配器实现可能抛任意异常
        raise LLMUnavailableError(f"{purpose} 调用失败", error=str(exc)) from exc
