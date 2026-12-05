"""结构化教训生成（说明书 §5.2 步骤 1、§4.3）。

教训必须含**动作、结果、原因、改进**四要素；同时产出 ``task_type`` / ``severity`` /
``outcome`` 供规则匹配与检索使用。``reuse_scope`` 是作用域判定的第一信号，
缺省时由写入侧按"是否含项目特有标识"推断（§5.2 步骤 2）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ams.config import Config
from ams.errors import SchemaValidationError
from ams.lessons.context import TaskContext
from ams.llm.provider import SideLLM, call_side_llm, parse_json_payload

SEVERITIES: tuple[str, ...] = ("low", "medium", "high")
LESSON_KINDS: tuple[str, ...] = ("best_practice", "pitfall", "anti_pattern")
REUSE_SCOPES: tuple[str, ...] = ("project", "global")

LESSON_EXTRACTION_SYSTEM = """你是 Agent 记忆系统的经验教训抽取器。只输出 JSON，不要解释。

任务：根据任务上下文，提炼一条可复用的判断性知识。

必须给出四个要素，且都用完整句子陈述：
1. action：当时做了什么
2. result：结果如何
3. reason：为什么会这样
4. improvement：下次应该改变什么

另外给出：
- title：不超过 20 字的标题（中文可用）
- task_type：任务类型，下划线或小写英文，例如 incident_response / feature_dev
- lesson_kind：best_practice / pitfall / anti_pattern
- severity：low / medium / high（判断错误的代价）
- outcome：success / failure / partial
- tags：2~5 个短标签
- reuse_scope：project（只对当前项目成立）或 global（可跨项目复用）
- rule_id：可选，kebab-case 短标识；留空则由系统生成

判定 reuse_scope 的规则：
- 提到具体仓库名、内部服务名、内部系统、公司私有流程 → project
- 通用的工程判断、方法论、跨项目都成立的结论 → global

输出格式（严格）：
{"title": "排查生产故障的优先级", "action": "...", "result": "...", "reason": "...",
 "improvement": "...", "task_type": "incident_response", "lesson_kind": "pitfall",
 "severity": "high", "outcome": "failure", "tags": ["deployment"], "reuse_scope": "global",
 "rule_id": "incident-priority"}"""

_FIELD_ALIASES = {
    "action": ("action", "what_did", "做了什么"),
    "result": ("result", "outcome_of_action", "结果"),
    "reason": ("reason", "why", "原因"),
    "improvement": ("improvement", "next_time", "下次应该改变"),
}


@dataclass(frozen=True, slots=True)
class LessonDraft:
    title: str
    action: str
    result: str
    reason: str
    improvement: str
    task_type: str
    lesson_kind: str
    severity: str
    outcome: str
    tags: tuple[str, ...]
    reuse_scope: str | None = None
    rule_id: str | None = None

    def body(self) -> str:
        """§4.3 规定的规则正文四要素。"""
        return (
            f"# 教训：{self.title}\n\n"
            f"- **当时做了什么**：{self.action}\n"
            f"- **结果如何**：{self.result}\n"
            f"- **为什么**：{self.reason}\n"
            f"- **下次应该改变**：{self.improvement}\n"
        )

    def to_memory_text(self) -> str:
        """全局教训写入 memories 时的 ``data``：自包含的一段判断性知识。"""
        return (
            f"{self.title}：{self.improvement}"
            f"（当时{self.action}，结果{self.result}，原因是{self.reason}）"
        )


def extract_lesson(llm: SideLLM, context: TaskContext, config: Config) -> LessonDraft:
    payload = call_side_llm(
        llm,
        system=LESSON_EXTRACTION_SYSTEM,
        user=context.render(),
        timeout_ms=config.side_llm_timeout_ms,
        purpose="结构化教训生成",
    )
    if isinstance(payload, str):
        payload = parse_json_payload(payload, purpose="结构化教训生成")
    return parse_lesson(payload)


def parse_lesson(payload: Any) -> LessonDraft:
    if not isinstance(payload, Mapping):
        raise SchemaValidationError(
            "教训生成返回值必须是对象", got=type(payload).__name__
        )

    elements = {name: _text(payload, aliases) for name, aliases in _FIELD_ALIASES.items()}
    missing = [name for name, value in elements.items() if not value]
    if missing:
        raise SchemaValidationError(f"教训缺四要素中的 {missing}", payload=dict(payload))

    # LLM 显式给 null 与缺字段等价：落到默认值；给了非法字符串才报错。
    severity = _enum(payload.get("severity") or "medium", SEVERITIES, "severity")
    lesson_kind = _enum(payload.get("lesson_kind") or "pitfall", LESSON_KINDS, "lesson_kind")
    outcome = _enum(payload.get("outcome") or "success", ("success", "failure", "partial"), "outcome")
    reuse_scope = payload.get("reuse_scope")
    reuse_scope = (
        _enum(reuse_scope, REUSE_SCOPES, "reuse_scope") if reuse_scope else None
    )
    tags = tuple(str(tag).strip() for tag in (payload.get("tags") or ()) if str(tag).strip())
    task_type = str(payload.get("task_type") or "general").strip() or "general"
    title = str(payload.get("title") or task_type).strip()[:60]
    rule_id = payload.get("rule_id")
    rule_id = str(rule_id).strip() if rule_id else None

    return LessonDraft(
        title=title,
        action=elements["action"],
        result=elements["result"],
        reason=elements["reason"],
        improvement=elements["improvement"],
        task_type=task_type,
        lesson_kind=lesson_kind,
        severity=severity,
        outcome=outcome,
        tags=tags,
        reuse_scope=reuse_scope,
        rule_id=rule_id,
    )


def _text(payload: Mapping[str, Any], aliases: tuple[str, ...]) -> str:
    for key in aliases:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _enum(value: Any, allowed: tuple[str, ...], field: str) -> str:
    text = str(value).strip().lower()
    if text not in allowed:
        raise SchemaValidationError(f"{field} 必须属于 {allowed}", value=value)
    return text
