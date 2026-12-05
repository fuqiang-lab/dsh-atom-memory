"""检索装配：四路并行 → RRF → 预算分配（说明书 §7、§8、§10.2）。

    search(query, scope, budget)
      ├─ 查询侧信号（实体抽取 / task_type 推断，超时降级）
      ├─ 语义路  ─┐
      ├─ BM25 路  ─┤→ RRF 融合（§7.2）→ [衰减乘子] → 按预算切分（§7.3）
      ├─ 实体路  ─┤
      └─ 项目规则路┘

遗忘功能的两个接入点都在这里，且都有明确边界：

- **可见性过滤**（增量指令 §2.3）落在各查询路自己的 WHERE 里，不是事后筛选；
  实体路不需要额外过滤——软删除已经把链接迁走，它天然只返回有效记忆。
- **衰减乘子**（§2.1）只乘在融合后的最终分数上，``rrf_fuse`` 一行不动；
  默认关闭，关闭时行为与改造前逐条一致。

``bm25_index`` 应当由调用方（API/服务层）长期持有：传 ``None`` 时每次检索都会新建
索引并全量重建，只适合一次性脚本与测试。

规则条目与记忆共用一套 RRF 打分（§7.2 的 ``w_rule=1.5``），但 ID 空间不同：
``rule_id`` 不上表，记忆 ID 形如 ``mem_*``。因此融合后按"是否命中规则 ID"分流到
``rules`` / ``memories`` 两个字段，同时满足 §7.2 的融合与 §7.3 的独立预算。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ams.config import Config
from ams.clock import utc_now_iso
from ams.embeddings import EmbeddingProvider
from ams.retrieval import rule_path
from ams.retrieval.bm25 import Bm25Index, tokens_of
from ams.retrieval.decay import apply_decay
from ams.retrieval.entity_path import search as search_entities
from ams.retrieval.fusion import rrf_fuse
from ams.retrieval.semantic import search as search_semantic
from ams.retrieval.query_models import QuerySignals, extract_signals
from ams.retrieval.types import RankedPath
from ams.retrieval.visibility import visible_filter
from ams.rules import RuleEntry, load_rules, rules_dir_for
from ams.scope import Scope
from ams.storage.db import Database
from ams.text.tokenize import keywords as extract_keywords

# 预算单位是字符数：说明书只给了比例（§7.3），没给单位。
DEFAULT_BUDGET_CHARS = 4000


@dataclass(frozen=True, slots=True)
class MemoryHit:
    memory_id: str
    score: float
    ranks: dict[str, int]
    data: str
    severity: str | None


@dataclass(frozen=True, slots=True)
class RuleHit:
    rule_id: str
    score: float
    entry: RuleEntry


@dataclass(frozen=True, slots=True)
class SearchResult:
    """§10.2 的返回结构（多出 ``rule_errors``：规则文件解析失败不是降级）。"""

    rules: list[RuleHit] = field(default_factory=list)
    memories: list[MemoryHit] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    degraded: list[str] = field(default_factory=list)
    rule_errors: tuple[str, ...] = ()
    signals: QuerySignals | None = None


def search(
    *,
    db: Database,
    config: Config,
    embeddings: EmbeddingProvider,
    scope: Scope,
    query: str,
    project_root: str | Path | None = None,
    query_models=None,
    bm25_index: Bm25Index | None = None,
    budget: int | None = None,
    top_n: int | None = None,
    include_forgotten: bool = False,
) -> SearchResult:
    if not query.strip():
        return SearchResult()

    now = utc_now_iso()
    signals = extract_signals(query_models, config, query)
    paths: list[RankedPath] = [
        search_semantic(
            db,
            config,
            embeddings,
            scope,
            query,
            top_n,
            now=now,
            include_forgotten=include_forgotten,
        ),
        _bm25_path(
            db,
            config,
            bm25_index,
            scope,
            query,
            top_n,
            now=now,
            include_forgotten=include_forgotten,
        ),
    ]
    entity_result = search_entities(db, config, embeddings, scope, signals.entities, top_n)
    if entity_result.ids:
        paths.append(entity_result)

    rule_result, rule_errors = rule_path.search(
        config,
        project_root,
        signals.task_type,
        extract_keywords(query),
    )
    if rule_result.ids:
        paths.append(rule_result)

    fused = rrf_fuse(paths, config)
    rule_ids = set(rule_result.ids)
    # 衰减只乘在融合后的最终分数上：RRF 的融合公式不受影响（§2.1 不变量 3）。
    if config.decay_enabled:
        fused = apply_decay(fused, db, config, now=now, skip_ids=rule_ids)
    entries = _entries_by_id(project_root)
    scores = {hit.memory_id: hit.score for hit in fused}

    rule_hits = [
        RuleHit(rule_id=hit.memory_id, score=hit.score, entry=entries[hit.memory_id])
        for hit in fused
        if hit.memory_id in rule_ids and hit.memory_id in entries
    ]
    memory_hits = _memory_hits(
        db,
        [hit for hit in fused if hit.memory_id not in rule_ids],
        now=now,
        include_forgotten=include_forgotten,
    )

    limit = DEFAULT_BUDGET_CHARS if budget is None else budget
    return SearchResult(
        rules=_truncate_rules(rule_hits, int(limit * config.budget_rule_ratio)),
        memories=_truncate_memories(memory_hits, int(limit * config.budget_memory_ratio)),
        scores=scores,
        degraded=list(signals.degraded),
        rule_errors=rule_errors,
        signals=signals,
    )


def _bm25_path(
    db: Database,
    config: Config,
    index: Bm25Index | None,
    scope: Scope,
    query: str,
    top_n: int | None,
    *,
    now: str | None = None,
    include_forgotten: bool = False,
) -> RankedPath:
    if config.top_n_bm25 <= 0:
        return RankedPath(name="bm25", ids=())
    index = index or Bm25Index(config)
    return index.search(
        db,
        scope,
        tokens_of(query),
        top_n,
        now=now,
        include_forgotten=include_forgotten,
    )


def _entries_by_id(project_root: str | Path | None) -> dict[str, RuleEntry]:
    if project_root is None:
        return {}
    return {entry.rule_id: entry for entry in load_rules(rules_dir_for(project_root)).entries}


def _memory_hits(
    db: Database,
    hits,
    *,
    now: str | None = None,
    include_forgotten: bool = False,
) -> list[MemoryHit]:
    if not hits:
        return []
    ids = [hit.memory_id for hit in hits]
    placeholders = ", ".join("?" for _ in ids)
    visible, visible_params = visible_filter(now, include_forgotten=include_forgotten)
    rows = {
        row["id"]: row
        for row in db.query(
            f"SELECT id, data, severity FROM memories WHERE id IN ({placeholders}) "
            f"AND {visible}",
            (*ids, *visible_params),
        )
    }
    result: list[MemoryHit] = []
    for hit in hits:
        row = rows.get(hit.memory_id)
        if row is None:  # 悬空引用，或融合后到取回之间被遗忘
            continue
        result.append(
            MemoryHit(
                memory_id=hit.memory_id,
                score=hit.score,
                ranks=dict(hit.ranks),
                data=row["data"],
                severity=row["severity"],
            )
        )
    return result


def _truncate_rules(hits: list[RuleHit], budget: int) -> list[RuleHit]:
    """规则命中即整条注入（§7.3），按得分顺序截断到预算。"""
    kept: list[RuleHit] = []
    used = 0
    for hit in hits:
        size = len(hit.entry.body)
        if kept and used + size > budget:
            break
        kept.append(hit)
        used += size
    return kept


def _truncate_memories(hits: list[MemoryHit], budget: int) -> list[MemoryHit]:
    """``severity=high`` 的教训保留优先权（§7.3），其余按 RRF 得分截断。"""
    priority = [hit for hit in hits if hit.severity == "high"]
    rest = [hit for hit in hits if hit.severity != "high"]
    kept: list[MemoryHit] = []
    used = 0
    for hit in [*priority, *rest]:
        size = len(hit.data)
        if kept and used + size > budget:
            continue
        kept.append(hit)
        used += size
    return kept
