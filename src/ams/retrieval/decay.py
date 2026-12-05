"""衰减因子（增量改造指令 §2.1）。

    score' = score × scale
    familiarity = w × recency + (1 - w) × usage
    scale       = scale_min + (scale_max - scale_min) × familiarity

- ``recency = 0.5 ** (elapsed_days / half_life_days)``，``elapsed`` 从**最近一次访问**
  算起；从未访问过的记忆用 ``created_at``，否则新记忆会被当成"无限陈旧"；
- ``usage = min(1, log1p(access_count) / log1p(access_saturation))``，饱和点之后不再加分，
  否则高频查询会凭次数压过相关性；
- ``w`` 是 ``config.decay_weight``（冷热与频次的混合权重），``scale_min``/``scale_max``
  同时承担"强度"与"最冷不得低于多少"两个职责。注意 ``scale_max`` 只有**冷热与频次都饱和**
  才取到：刚写入但从未被用过（``usage=0``）的记忆落在 ``scale_min + w×(scale_max-scale_min)``，
  这是有意的——"新"不等于"有用"。

三个不变量：

1. **只改排序不改召回集**：ID 集合与输入完全相同，只有顺序可能变；
2. **不参与 RRF**：乘子在融合完成之后才施加，融合算法的可解释性不被污染；
3. **默认关闭**：``decay_enabled=False`` 时本模块的函数根本不会被调用。

访问时间与计数由 ``MemoryStore.record_access`` 维护，且只对**真正进入注入预算**的记忆
递增——候选集递增会让高频查询自我强化。
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Collection, Iterable, Sequence

from ams.clock import parse_iso, utc_now
from ams.config import Config
from ams.retrieval.types import FusedHit
from ams.storage.db import Database

SECONDS_PER_DAY = 86400.0


def recency_weight(elapsed_days: float, config: Config) -> float:
    """指数衰减：经过一个半衰期权重减半。"""
    if elapsed_days <= 0:
        return 1.0
    return 0.5 ** (elapsed_days / config.decay_half_life_days)


def usage_weight(access_count: int, config: Config) -> float:
    """对数饱和：前几次访问涨得快，到饱和点后封顶为 1。"""
    if access_count <= 0:
        return 0.0
    saturation = math.log1p(config.decay_access_saturation)
    if saturation <= 0:
        return 0.0
    return min(1.0, math.log1p(access_count) / saturation)


def decay_scale(
    *,
    last_activity_at: str | None,
    access_count: int,
    config: Config,
    moment: datetime,
) -> float:
    """单条记忆的缩放乘子，落在 ``[scale_min, scale_max]`` 闭区间内。"""
    elapsed_days = 0.0
    if last_activity_at:
        elapsed_days = max(0.0, (moment - parse_iso(last_activity_at)).total_seconds() / SECONDS_PER_DAY)
    familiarity = (
        config.decay_weight * recency_weight(elapsed_days, config)
        + (1.0 - config.decay_weight) * usage_weight(access_count, config)
    )
    scale = config.decay_scale_min + (config.decay_scale_max - config.decay_scale_min) * familiarity
    return min(config.decay_scale_max, max(config.decay_scale_min, scale))


def apply_decay(
    hits: Sequence[FusedHit],
    db: Database,
    config: Config,
    *,
    now: str | None = None,
    skip_ids: Collection[str] = (),
) -> list[FusedHit]:
    """对融合后的结果乘上衰减乘子并重新排序。

    ``skip_ids`` 里的条目（规则 ID）原样保留：规则是文件、没有访问记录，
    拿默认乘子去缩放它们等于凭空给规则降权。
    """
    moment = parse_iso(now) if now else utc_now()
    memory_ids = [hit.memory_id for hit in hits if hit.memory_id not in skip_ids]
    scales = _scales(db, memory_ids, config, moment)

    decayed = [
        hit
        if hit.memory_id in skip_ids
        else FusedHit(
            memory_id=hit.memory_id,
            score=hit.score * scales.get(hit.memory_id, config.decay_scale_max),
            ranks=hit.ranks,
        )
        for hit in hits
    ]
    # 与 rrf_fuse 相同的确定序：分高在前，同分按 ID，保证结果可复现
    decayed.sort(key=lambda hit: (-hit.score, hit.memory_id))
    return decayed


def _scales(
    db: Database, memory_ids: Iterable[str], config: Config, moment: datetime
) -> dict[str, float]:
    ids = list(memory_ids)
    if not ids:
        return {}
    placeholders = ", ".join("?" for _ in ids)
    rows = db.query(
        f"SELECT id, created_at, last_accessed_at, access_count FROM memories "
        f"WHERE id IN ({placeholders})",
        tuple(ids),
    )
    return {
        row["id"]: decay_scale(
            last_activity_at=row["last_accessed_at"] or row["created_at"],
            access_count=int(row["access_count"] or 0),
            config=config,
            moment=moment,
        )
        for row in rows
    }
