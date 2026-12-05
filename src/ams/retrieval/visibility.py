"""检索层可见性过滤（增量改造指令 §2.3）。

默认可见 = 未过期 **且** 未被取代 **且** 未软删除。过滤必须是**查询层的 WHERE 条件**：
事后在应用层筛会先吃掉候选配额，结果是"过滤后不足 N 条"，而且会让 BM25 的 df / idf
在包含不可见文档的语料上算出可解释性更差的分数。

``include_forgotten=True`` 只给管理员/调试用：三种"不可见"状态一起放行，因为对使用者
来说它们的观察结果相同（查不到），差别只在于能不能恢复。
"""

from __future__ import annotations

from typing import Any

from ams.clock import utc_now_iso

VISIBLE_CLAUSE = (
    "(forgotten_at IS NULL AND superseded_by IS NULL "
    "AND (expires_at IS NULL OR expires_at > ?))"
)


def visible_filter(
    now: str | None = None, *, include_forgotten: bool = False
) -> tuple[str, tuple[Any, ...]]:
    """返回可直接 ``AND`` 到既有条件后的片段与参数。

    时间统一 UTC ISO8601 文本，过期判断就是字符串比较（ADR I5）。
    """
    if include_forgotten:
        return "1 = 1", ()
    return VISIBLE_CLAUSE, (now or utc_now_iso(),)
