"""写入侧实体抽取（说明书 §4.5.1、§5.1 步骤 5）。

- 抽取由**旁路 LLM** 完成，与事实抽取同批次，不额外增加调用轮次；
- 中文无空格边界，复合名词短语必须依赖 LLM 的语义判断，不得用分词结果充当实体；
- 抽取失败（超时 / 格式异常）不阻塞事实写入，调用方把 ``entity_link_status`` 标为 ``skipped``。

LLM 的输出不直接采信：本模块在 ``parse_entities`` 里做第二道闸门（泛称、停用词、纯数字、
枚举、去重），因为 §4.5.1 的排除清单是硬约束，不能只写在提示词里。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from ams.config import Config
from ams.errors import SchemaValidationError
from ams.llm.provider import SideLLM, call_side_llm, parse_json_payload, require_json_object
from ams.text.tokenize import STOPWORDS

ENTITY_TYPES: tuple[str, ...] = (
    "person",
    "org",
    "product",
    "tool",
    "project",
    "place",
    "event",
    "other",
)
_ENTITY_TYPE_SET = frozenset(ENTITY_TYPES)

# §4.5.1「明确排除」：泛称代词与角色词。与 STOPWORDS 分开维护，
# 因为这里出现的是**概念级**禁止项，与分词停用词表用途不同。
GENERIC_TERMS: frozenset[str] = frozenset(
    term.lower()
    for term in (
        "用户", "我", "你", "他", "她", "它", "我们", "你们", "他们", "咱们",
        "系统", "agent", "助手", "客户", "人工", "管理员", "开发者", "所有人", "大家",
        "user", "assistant", "system", "the user", "someone",
    )
)

# 单条记忆的实体数上限：防止 LLM 失控输出把实体集合写爆。
MAX_ENTITIES_PER_TEXT = 64

_QUOTE_PAIRS = ("“", "”", "\"", "'", "「", "」", "『", "』")

ENTITY_EXTRACTION_SYSTEM = """你是 Agent 记忆系统的实体抽取器。只输出 JSON，不要输出解释或标记。

任务：从给定文本中抽取「实体」——可作为检索信号的专有名词。

按优先级抽取：
1. 专有名词：人名、组织名、产品名、工具名、项目名、地名
2. 引号内文本：“…”、'…'、「…」、『…』 中的内容
3. 复合名词短语：由 2 个以上名词性成分组成、且在语料中低频出现的短语

不得抽取：
- 泛称代词与角色词：用户、我、你、他、系统、Agent、助手、客户
- 通用动词与形容词
- 停用词与标点
- 纯数字（版本号、错误码等有标识意义的数字串除外）

中文没有空格边界，判断复合名词短语必须依据语义，不得按空格切分。

entity_type 只能取：person / org / product / tool / project / place / event / other

输出格式（严格）：
{"entities": [{"name": "kubectl", "type": "tool"}]}

没有实体时输出：{"entities": []}"""


@dataclass(frozen=True, slots=True)
class EntityMention:
    """一条待链接的实体提及。"""

    canonical_name: str
    entity_type: str


def build_prompt(text: str) -> str:
    return f"文本：\n{text}\n\n请按约定格式输出该文本中的实体。"


def extract_entities(llm: SideLLM, text: str, config: Config) -> list[EntityMention]:
    """调用旁路 LLM 抽取实体；失败时抛异常，由调用方降级为 skipped。"""
    if not text or not text.strip():
        return []
    payload = call_side_llm(
        llm,
        system=ENTITY_EXTRACTION_SYSTEM,
        user=build_prompt(text),
        timeout_ms=config.side_llm_timeout_ms,
        purpose="实体抽取",
    )
    if isinstance(payload, str):
        payload = parse_json_payload(payload, purpose="实体抽取")
    return parse_entities(payload)


def parse_entities(payload: Any) -> list[EntityMention]:
    """把 LLM 返回值规范化为去重后的实体列表，并执行 §4.5.1 的排除清单。"""
    raw_items = _raw_items(payload)
    result: list[EntityMention] = []
    seen: set[str] = set()
    for item in raw_items:
        name, entity_type = _split_item(item)
        if not _keep(name):
            continue
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(EntityMention(canonical_name=name, entity_type=entity_type))
        if len(result) >= MAX_ENTITIES_PER_TEXT:
            break
    return result


def _raw_items(payload: Any) -> Iterable[Any]:
    if isinstance(payload, dict):
        payload = require_json_object(payload, purpose="实体抽取")
        items = payload.get("entities", payload.get("items", []))
        if items is None:
            return []
        if not isinstance(items, list):
            raise SchemaValidationError("实体抽取的 entities 字段必须是数组")
        return items
    if isinstance(payload, list):
        return payload
    raise SchemaValidationError(
        "实体抽取返回值必须是对象或数组", got=type(payload).__name__
    )


def _split_item(item: Any) -> tuple[str, str]:
    if isinstance(item, str):
        return item.strip(), "other"
    if not isinstance(item, Mapping):
        raise SchemaValidationError(
            "实体条目必须是对象或字符串", got=type(item).__name__
        )
    name = item.get("name") or item.get("canonical_name") or item.get("entity") or ""
    raw_type = item.get("type") or item.get("entity_type") or "other"
    entity_type = str(raw_type).strip().lower()
    if entity_type not in _ENTITY_TYPE_SET:
        # 枚举外的类型收敛为 other，而不是丢实体（§4.5.5 不得自由扩展）
        entity_type = "other"
    return str(name).strip(), entity_type


def _keep(name: str) -> bool:
    if not name or not name.strip():
        return False
    if len(name) > 64:
        return False
    if name.casefold() in GENERIC_TERMS or name in STOPWORDS:
        return False
    if name.isdigit():
        return False
    if _QUOTE_PAIRS.count(name) or all(char in _QUOTE_PAIRS for char in name):
        return False
    # 纯标点
    return any(char.isalnum() or "\u4e00" <= char <= "\u9fff" for char in name)
