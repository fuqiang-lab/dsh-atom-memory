"""项目规则路（说明书 §7.1.2、§8.2）。

命中规则：

- ``task_type`` 与推断结果**完全匹配** → 权重 1.0；
- ``tags`` 与查询关键词有交集 → 权重 0.5；
- 两者都命中取最大值 1.0。

排序：命中权重降序 → ``severity`` 降序 → ``rule_id``（保证顺序稳定）。
条数受 ``top_n_rule`` 与 ``rule_injection_cap`` 双重约束（§8.2）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from ams.config import Config
from ams.retrieval.types import RankedPath
from ams.rules import RuleEntry, load_rules, rules_dir_for

TASK_TYPE_WEIGHT = 1.0
TAG_WEIGHT = 0.5


def search(
    config: Config,
    project_root: str | Path | None,
    task_type: str | None,
    keywords: Sequence[str],
    limit: int | None = None,
) -> tuple[RankedPath, tuple[str, ...]]:
    """返回 ``(规则路结果, 解析错误列表)``；``project_root`` 为空表示不在项目上下文。"""
    if project_root is None:
        return RankedPath(name="rule", ids=()), ()

    result = load_rules(rules_dir_for(project_root))
    cap = config.top_n_rule if limit is None else min(limit, config.rule_injection_cap)
    if cap <= 0:
        return RankedPath(name="rule", ids=()), result.errors

    keyword_set = {keyword.casefold() for keyword in keywords}
    scored: list[tuple[RuleEntry, float]] = []
    for entry in result.entries:
        weight = _match_weight(entry, task_type, keyword_set)
        if weight > 0.0:
            scored.append((entry, weight))

    scored.sort(key=lambda item: (-item[1], -item[0].severity_rank, item[0].rule_id))
    top = scored[:cap]
    return (
        RankedPath(
            name="rule",
            ids=tuple(entry.rule_id for entry, _ in top),
            scores={entry.rule_id: weight for entry, weight in top},
        ),
        result.errors,
    )


def _match_weight(entry: RuleEntry, task_type: str | None, keywords: set[str]) -> float:
    weight = 0.0
    if task_type and entry.task_type == task_type:
        weight = TASK_TYPE_WEIGHT
    if keywords and {tag.casefold() for tag in entry.tags} & keywords:
        weight = max(weight, TAG_WEIGHT)
    return weight


def rule_entries(project_root: str | Path | None) -> tuple[RuleEntry, ...]:
    """按 ID 取回命中规则的完整条目（供注入层使用）。"""
    if project_root is None:
        return ()
    return load_rules(rules_dir_for(project_root)).entries
