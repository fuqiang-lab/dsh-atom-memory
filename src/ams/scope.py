"""作用域（说明书 §2.1、§4.5.6、§14 第 5 条）。

硬约束：
- ``tenant_id`` 必填；``user_id`` / ``agent_id`` / ``project_id`` 可缺省。
- ``project_id=None`` 表示全局（§4.1 字段约束），落库时统一编码为空串。
- scope 是 **filter**，不是 boost（§14 第 5 条）。任何以加权替代过滤的实现都是错的。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from ams.errors import InvalidScopeError

EntityScopeLevel = Literal["tenant", "user"]

# 落库占位：SQLite 的唯一索引把 NULL 视为互不相等，全局记忆将无法按 hash 去重，
# 因此 scope 分量统一存空串。详见 ADR-0001「空作用域编码」。
EMPTY = ""


def _optional(value: str | None) -> str | None:
    """空串与缺失等价：落库时空串是 NULL 的占位表示（ADR I1）。"""
    if value is None:
        return None
    text = str(value)
    return text or None


def _normalize(value: str | None) -> str:
    return EMPTY if value is None else value


@dataclass(frozen=True, slots=True)
class Scope:
    """一次写入或检索的归属边界。"""

    tenant_id: str
    user_id: str | None = None
    agent_id: str | None = None
    project_id: str | None = None
    extra: dict[str, str] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if not self.tenant_id or not self.tenant_id.strip():
            raise InvalidScopeError("scope.tenant_id 不得为空", scope=self.as_dict())
        for name in ("user_id", "agent_id", "project_id"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise InvalidScopeError(f"scope.{name} 必须是字符串或 None", scope=self.as_dict())

    @property
    def is_global(self) -> bool:
        """project_id 为空即全局作用域（§4.1：``null`` 表示全局）。"""
        return not self.project_id

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Scope":
        """从队列 payload / 外部 JSON 复原 scope（缺省分量保持 None）。"""
        payload = data or {}
        if "tenant_id" not in payload:
            raise InvalidScopeError("scope 字典缺少 tenant_id", scope=payload)
        return cls(
            tenant_id=str(payload["tenant_id"]),
            user_id=_optional(payload.get("user_id")),
            agent_id=_optional(payload.get("agent_id")),
            project_id=_optional(payload.get("project_id")),
        )

    def as_dict(self) -> dict[str, str | None]:
        return {
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "agent_id": self.agent_id,
            "project_id": self.project_id,
        }

    @classmethod
    def from_columns(
        cls,
        tenant_id: str,
        user_id: str = EMPTY,
        agent_id: str = EMPTY,
        project_id: str = EMPTY,
    ) -> "Scope":
        """从落库的 4 个分量复原 Scope（空串还原为 None，与 ``columns()`` 互逆）。"""
        return cls(
            tenant_id=tenant_id,
            user_id=_optional(user_id),
            agent_id=_optional(agent_id),
            project_id=_optional(project_id),
        )

    def columns(self) -> dict[str, str]:
        """落库用的 4 个 scope 分量，None 归一为空串。"""
        return {
            "tenant_id": self.tenant_id,
            "user_id": _normalize(self.user_id),
            "agent_id": _normalize(self.agent_id),
            "project_id": _normalize(self.project_id),
        }

    def memory_filter(self) -> tuple[str, list[str]]:
        """memories 表的过滤条件：完整 scope 精确匹配，缺省分量按空串匹配。"""
        columns = self.columns()
        clause = " AND ".join(f"{name} = ?" for name in ("tenant_id", "user_id", "agent_id", "project_id"))
        return clause, [
            columns["tenant_id"],
            columns["user_id"],
            columns["agent_id"],
            columns["project_id"],
        ]

    def entity_filter(self, level: EntityScopeLevel = "tenant") -> tuple[str, list[str]]:
        """entities 表的过滤条件。

        ``tenant_id`` 恒为硬过滤，且必须落到 SQL（§4.5.6：不得在应用层事后过滤）。

        - ``level="tenant"``：租户内全局共享，不同用户的同名实体合并。
        - ``level="user"``：再叠加 user_id 隔离；此时缺 user_id 无法定位实体，报 InvalidScopeError。
        """
        if level == "tenant":
            return "tenant_id = ?", [self.tenant_id]
        if self.user_id is None:
            raise InvalidScopeError(
                "entity_scope_level=user 时 scope 必须携带 user_id", scope=self.as_dict()
            )
        return "tenant_id = ? AND user_scope = ?", [self.tenant_id, self.user_id]

    def entity_user_scope(self, level: EntityScopeLevel = "tenant") -> str:
        """entities.user_scope 列取值：tenant 级存空串，user 级存 user_id。"""
        if level == "tenant":
            return EMPTY
        return self.entity_filter("user")[1][1]
