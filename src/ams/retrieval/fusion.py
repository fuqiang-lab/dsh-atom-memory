"""RRF 融合（说明书 §7.2、§7.2.1）。

    score(d) = Σ_r w_r / (k + rank_r(d))

- 只用排名，不用各路原始分数——四路量纲不同（余弦、BM25、idf 加权和、规则权重）；
- 候选按记忆 ID 去重，同一记忆在多路出现时各路的 rank 分别记录；
- **重叠不惩罚**：多路共识本身就提高得分，这是设计意图；
- **重叠上限保护**（§7.2.1，组 D 裁决 D3）：某条在 ≥3 路进入 top-10 时，
  得分软性压到"排除它之后的最高分 × 1.5"，防止单条垄断注入预算。
"""

from __future__ import annotations

from typing import Iterable, Sequence

from ams.config import Config
from ams.retrieval.types import FusedHit, PathName, RankedPath


def path_weight(name: PathName, config: Config) -> float:
    return {
        "sem": config.rrf_w_sem,
        "bm25": config.rrf_w_bm25,
        "ent": config.rrf_w_ent,
        "rule": config.rrf_w_rule,
    }[name]


def rrf_fuse(paths: Iterable[RankedPath], config: Config) -> list[FusedHit]:
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}

    for path in paths:
        weight = path_weight(path.name, config)
        if weight <= 0.0:
            continue
        for rank, memory_id in enumerate(path.ids, start=1):
            scores[memory_id] = scores.get(memory_id, 0.0) + weight / (config.rrf_k + rank)
            ranks.setdefault(memory_id, {})[path.name] = rank

    if config.rrf_overlap_soft_cap_enabled:
        _apply_soft_cap(scores, ranks, config)

    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [FusedHit(memory_id=memory_id, score=score, ranks=ranks[memory_id]) for memory_id, score in ordered]


def _apply_soft_cap(scores: dict[str, float], ranks: dict[str, dict[str, int]], config: Config) -> None:
    eligible = {
        memory_id
        for memory_id, per_path in ranks.items()
        if sum(1 for rank in per_path.values() if rank <= config.rrf_overlap_trigger_depth)
        >= config.rrf_overlap_trigger_paths
    }
    if not eligible:
        return
    # 按当前得分降序处理，逐条把得分压到"排除它之后的最高分 × ratio"。
    for memory_id in sorted(scores, key=lambda item: (-scores[item], item)):
        if memory_id not in eligible:
            continue
        others: Sequence[float] = [score for other, score in scores.items() if other != memory_id]
        if not others:
            continue
        cap = config.rrf_overlap_soft_cap_ratio * max(others)
        scores[memory_id] = min(scores[memory_id], cap)
