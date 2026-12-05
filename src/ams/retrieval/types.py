"""检索路径的公共类型（说明书 §7.1、§7.2）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping

PathName = Literal["sem", "bm25", "ent", "rule"]


@dataclass(frozen=True, slots=True)
class RankedPath:
    """一路检索的结果：按排名排列的记忆 ID 与各路自己的分数。

    ``scores`` 只用于日志与调试——RRF 只用 ``ids`` 的顺序，不用原始分数（§2.1 RRF），
    这正是四路量纲不同也能融合的原因。
    """

    name: PathName
    ids: tuple[str, ...]
    scores: Mapping[str, float] = field(default_factory=dict)
    # 实体路专有：链接存在但主集合已删除的记忆 ID（§4.5.4 悬空引用防护）
    dangling_ids: tuple[str, ...] = ()
    degraded: str | None = None

    def __len__(self) -> int:
        return len(self.ids)


@dataclass(frozen=True, slots=True)
class FusedHit:
    """RRF 融合后的单条结果。"""

    memory_id: str
    score: float
    ranks: Mapping[str, int]
