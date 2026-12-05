"""统一异常层级（说明书 §10.7）。

约定：
- 接口正常返回或抛本模块的异常，不外泄 sqlite3 / HTTP 客户端的原始异常。
- 写入侧的旁路 LLM 失败不外抛，按 §5.1 降级为 entity_link_status="skipped"；
  维护侧失败外抛 LLMUnavailableError，由调度器推迟到下一周期（§9.1.3 第 4 条）。
"""

from __future__ import annotations

from typing import Any


class AMSError(Exception):
    """记忆系统内部错误的基类。

    ``context`` 承载定位用的结构化字段（如 scope、memory_id、endpoint），
    只用于日志与排查，不参与流程分支。
    """

    def __init__(self, message: str, **context: Any) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = context

    def __str__(self) -> str:
        if not self.context:
            return self.message
        pairs = ", ".join(f"{key}={value!r}" for key, value in self.context.items())
        return f"{self.message} ({pairs})"


class InvalidScopeError(AMSError):
    """scope 非法：tenant_id 为空，或实体按用户隔离时缺 user_id（§4.5.6）。"""


class SchemaValidationError(AMSError):
    """payload / frontmatter 不满足 schema：缺必填、类型不符、枚举越界。"""


class DuplicateMemoryError(AMSError):
    """编辑后的记忆与同作用域内已有记忆 hash 重复（DSH 插件说明书 §13.4.3）。

    单独成类而不是复用 ``SchemaValidationError``：插件要把"用户改成了已存在的记忆"
    映射成自己的 DuplicateMemoryError 并给出可读提示，而不是笼统的 schema 错误。
    """


class StorageUnavailableError(AMSError):
    """SQLite 写入失败且重试耗尽（含 database is locked 超时）。"""


class LLMUnavailableError(AMSError):
    """旁路 LLM 或查询侧轻量模型不可用。写入侧不外抛，维护侧外抛。"""


class ApprovalNotFoundError(AMSError):
    """approval_id 在审批暂存区中不存在（§10.3 check_approval / resolve_approval）。"""


class ApprovalRequiredError(AMSError):
    """全局 Skill 落盘时缺 approved_by / approved_at，审批门禁拒绝（§4.4、§11 #13）。"""
