"""真实数据评测指标（bench/evaluate.py 与 pytest 共用同一实现）。

指标口径：
- **A 身份检索**：查询 = episode 原文，Top-5 是否含自身（校验向量/作用域/类型过滤管道）
- **B 关键词检索**：查询向量取"某一条相关记忆的表述"，其余含该词的记忆靠 BM25 召回；
  分别算纯语义与四路融合的 Recall@5。§12.3 的"相对基线 1.2 倍"在基线
  ≥ 1/1.2 ≈ 0.833 时数学上不可达（召回率天花板 1.0），因此同时输出规模无关的
  ``error_reduction``（误差下降比例）
- **C 实体链接**：以库内实体名在摘要中的出现为 ground truth，算精确率/召回率
"""

from __future__ import annotations

import statistics
from collections import defaultdict

from ams.entities import EntityLinker
from ams.retrieval.semantic import search as semantic_search
from ams.scope import Scope

from bench.harness import TENANT, Bench, mentions_in, terms_in

TOP_N = 5


class OracleLLM:
    """把"已知实体名出现在文本里"当作抽取结果，隔离掉 NER 质量的影响。"""

    def __init__(self, names):
        self.names = names

    def complete_json(self, *, system: str, user: str, timeout_ms: int):
        return {"entities": [{"name": name, "type": "other"} for name in mentions_in(user, self.names)]}


def identity_recall(bench: Bench, top_n: int = TOP_N) -> float:
    hits = 0
    for episode in bench.episodes:
        result = bench.ams.search(episode["summary"], bench.scope(episode), top_n=top_n)
        if episode["memory_id"] in [hit.memory_id for hit in result.memories]:
            hits += 1
    return hits / len(bench.episodes)


def keyword_probes(bench: Bench, limit: int = 80) -> list[str]:
    term_docs: dict[str, set[str]] = defaultdict(set)
    for episode in bench.episodes:
        for term in set(terms_in(episode["summary"])):
            term_docs[term].add(episode["memory_id"])
    rare = [
        term
        for term, docs in term_docs.items()
        if 2 <= len(docs) <= 4 and len(term) >= 2
    ]
    rare.sort(key=lambda term: (-len(term_docs[term]), term))
    return rare[:limit]


def keyword_metrics(bench: Bench, top_n: int = TOP_N, limit: int = 80) -> dict:
    term_docs: dict[str, set[str]] = defaultdict(set)
    for episode in bench.episodes:
        for term in set(terms_in(episode["summary"])):
            term_docs[term].add(episode["memory_id"])

    vectors = {episode["memory_id"]: bench.embeddings.table[episode["summary"]] for episode in bench.episodes}
    project_of = {episode["memory_id"]: episode["project_id"] for episode in bench.episodes}

    probes = keyword_probes(bench, limit)
    semantic_hits = fused_hits = used = 0
    semantic_recall = fused_recall = 0.0
    semantic_mrr = fused_mrr = 0.0

    for term in probes:
        relevant = term_docs[term]
        project = project_of[sorted(relevant)[0]]
        local = {doc for doc in relevant if project_of[doc] == project}
        if not local:
            continue
        used += 1
        anchor = sorted(local)[0]
        bench.embeddings.table[term] = vectors[anchor]
        scope = Scope(tenant_id=TENANT, project_id=project)

        baseline_ids = list(semantic_search(bench.ams.db, bench.config, bench.embeddings, scope, term, top_n).ids)
        fused_ids = [hit.memory_id for hit in bench.ams.search(term, scope, top_n=top_n).memories]

        semantic_recall += len(local & set(baseline_ids)) / len(local)
        fused_recall += len(local & set(fused_ids)) / len(local)
        if local & set(baseline_ids):
            semantic_hits += 1
            semantic_mrr += 1 / (1 + min(baseline_ids.index(doc) for doc in local & set(baseline_ids)))
        if local & set(fused_ids):
            fused_hits += 1
            fused_mrr += 1 / (1 + min(fused_ids.index(doc) for doc in local & set(fused_ids)))

    def ratio(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator else 0.0

    sem = ratio(semantic_recall, used)
    fus = ratio(fused_recall, used)
    return {
        "query_probes": used,
        "semantic_hit_rate_at_5": ratio(semantic_hits, used),
        "fused_hit_rate_at_5": ratio(fused_hits, used),
        "semantic_recall_at_5": sem,
        "fused_recall_at_5": fus,
        "semantic_mrr": ratio(semantic_mrr, used),
        "fused_mrr": ratio(fused_mrr, used),
        "semantic_error_at_5": 1.0 - sem,
        "fused_error_at_5": 1.0 - fus,
        # 误差下降 = (基线误差 - 融合误差) / 基线误差；不召回率天花板影响
        "error_reduction": ratio(fus - sem, 1.0 - sem),
        "recall_ratio_vs_semantic": ratio(fus, sem),
        "mrr_ratio_vs_semantic": ratio(ratio(fused_mrr, used), ratio(semantic_mrr, used)),
    }


def entity_metrics(bench: Bench) -> dict:
    names = bench.entity_names()
    name_of = {entity["entity_id"]: entity["name"] for entity in bench.entities}
    linker = EntityLinker(bench.ams.db, bench.config, OracleLLM(names), bench.embeddings)

    true_positive = linked_total = truth_total = 0
    per_episode: list[float] = []
    for episode in bench.episodes:
        truth = set(mentions_in(episode["summary"], names))
        if not truth:
            continue
        outcome = linker.link(episode["memory_id"], episode["summary"], bench.scope(episode))
        linked = {name_of[entity_id] for entity_id in outcome.entity_ids if entity_id in name_of}
        truth_total += len(truth)
        linked_total += len(linked)
        true_positive += len(truth & linked)
        per_episode.append(len(truth & linked) / len(truth))

    return {
        "entity_episodes": len(per_episode),
        "entity_precision": true_positive / linked_total if linked_total else 0.0,
        "entity_recall": true_positive / truth_total if truth_total else 0.0,
        "entity_recall_median": statistics.median(per_episode) if per_episode else 0.0,
    }


def evaluate(bench: Bench) -> dict:
    report = {"fixture_episodes": len(bench.episodes), "fixture_entities": len(bench.entities)}
    report["identity_recall_at_5"] = identity_recall(bench)
    report.update(keyword_metrics(bench))
    report.update(entity_metrics(bench))
    return report
