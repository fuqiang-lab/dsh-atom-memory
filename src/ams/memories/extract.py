"""原子事实抽取（说明书 §5.1 步骤 1、§2.1「原子事实」）。

约束（§5.1）：
- **单次**旁路 LLM 调用完成抽取，不允许"抽取 → 再判断 UPDATE/DELETE"的多阶段方案；
- ADD-only、"一事一条"、独立自包含；
- LLM 输出同样过第二道闸门（非空、超长、批内重复、数量上限）。
"""

from __future__ import annotations

from typing import Any, Iterable

from ams.config import Config
from ams.errors import SchemaValidationError
from ams.llm.provider import SideLLM, call_side_llm, parse_json_payload

# 单条事实的字符上限：超过说明 LLM 没做到"不可再分"，本地拦掉而不是入库。
MAX_FACT_CHARS = 1000

# 单次调用的产出上限：防止异常输出把一次写入变成批量灌库。
MAX_FACTS_PER_CALL = 50

FACT_EXTRACTION_SYSTEM = """你是 Agent 记忆系统的原子事实抽取器。只输出 JSON，不要解释。

任务：从对话中抽取值得长期保存的**新原子事实**。

规则：
1. ADD-only：只输出文本中出现的、可复用的事实，不推断、不补全、不合并。
2. 一事一条，按**主体**归并：每条以"主语 + 一个属性或动作"为单位。区分主体——同一主体
   的同一件事写成一条完整陈述，不切碎；不同主体的两件事才拆开。下面两个反例必须避免：
   - 错（切碎同一主体）：同一段 agent 预设描述被拆成"角色定位是研究助理""服务于文献查新"
     "服务于实验设计"三条；
   - 错（拼合不同主体）：把"审批策略已变更"和"作用域未生效"合成一条。
3. 独立自包含：单看这一条就能理解，不用"他""那个""上面说的"等依赖上下文的指代。
4. 只保留长期有效且**不可重新获得**的信息：用户的偏好、身份、约定、硬性约束、决策及其
   理由、事实性结论。
5. 丢弃（若命中任一，直接不输出）：
   - 寒暄与客套、致谢、确认、提问、催办；
   - 临时状态、一次性操作指令（"只读核查""不要改文件""提交并推送"）；
   - 系统通知、环境声明、审批策略变更、工具报错与系统侧观察；
   - 可一条命令或一次文件读取重新获得的内容：**绝对路径、端口、行号、文件清单、
     配置字面量、模型维度、版本号**；
   - 已经写在项目文件里的成段内容（agent 预设的提示词措辞、配置文件名、preset id）。
     这类只存**指针**，例如"科研模式的写作约束以 cordis.patch.yml 为唯一来源"；
   - 重复表述、无证据的推测。
6. **可重新获得判据**：写入前自问"能否用一次 ls / read / curl 拿回来？"能，就不写。
7. 断言即证据：把"某处存在缺陷""作用域没生效"这类**待办或假设**写成待办，不要写成既成事实；
   无法核实时不加断言。

输出格式（严格）：
{"facts": ["用户对花生过敏", "用户的项目代号是 Apollo"]}

没有值得保存的事实时输出：{"facts": []}"""


def build_user_prompt(conversation: str) -> str:
    return f"对话：\n{conversation}\n\n请按约定格式输出其中的原子事实。"


def extract_facts(llm: SideLLM, conversation: str, config: Config) -> list[str]:
    """单次旁路调用抽取原子事实；传输/格式错误向上抛，由调用方决定重试或放弃。"""
    if not conversation or not conversation.strip():
        return []
    payload = call_side_llm(
        llm,
        system=FACT_EXTRACTION_SYSTEM,
        user=build_user_prompt(conversation),
        timeout_ms=config.side_llm_timeout_ms,
        purpose="原子事实抽取",
    )
    if isinstance(payload, str):
        payload = parse_json_payload(payload, purpose="原子事实抽取")
    return parse_facts(payload)


def parse_facts(payload: Any) -> list[str]:
    """规范化 LLM 返回值：去空白、丢空串与超长、批内去重、限数量。"""
    items = _raw_facts(payload)
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = _normalize(item)
        if not text or len(text) > MAX_FACT_CHARS:
            continue
        key = " ".join(text.split()).casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
        if len(result) >= MAX_FACTS_PER_CALL:
            break
    return result


def _raw_facts(payload: Any) -> Iterable[Any]:
    if isinstance(payload, dict):
        for key in ("facts", "items", "memories"):
            if key in payload:
                value = payload[key]
                if value is None:
                    return []
                if not isinstance(value, list):
                    raise SchemaValidationError(f"原子事实抽取的 {key} 字段必须是数组")
                return value
        raise SchemaValidationError("原子事实抽取返回的对象缺少 facts 字段")
    if isinstance(payload, list):
        return payload
    raise SchemaValidationError(
        "原子事实抽取返回值必须是对象或数组", got=type(payload).__name__
    )


def _normalize(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        for key in ("data", "fact", "text", "content"):
            value = item.get(key)
            if isinstance(value, str):
                return value.strip()
        raise SchemaValidationError("原子事实条目缺少文本字段", keys=sorted(map(str, item)))
    raise SchemaValidationError("原子事实条目必须是字符串或对象", got=type(item).__name__)


def conversation_text(messages: str | Iterable[Any]) -> str:
    """把会话消息渲染成提示词可用的文本（§5.1 输入：对话消息列表）。"""
    if isinstance(messages, str):
        return messages.strip()
    lines: list[str] = []
    for message in messages:
        if isinstance(message, dict):
            role = str(message.get("role", "user")).strip() or "user"
            content = str(message.get("content", "")).strip()
        else:
            role, content = "user", str(message).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)
