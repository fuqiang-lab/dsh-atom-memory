"""配置项（说明书 §9.1.4、§10.6、§13）。

加载顺序：默认值 → YAML 文件 → 环境变量（``AMS_`` 前缀）→ 显式 overrides。
未知键直接报错：配置项拼错（如把 ``query_*`` 写成 ``side_llm_*``）是 §11 #22 的
主要风险来源，静默忽略会把查询侧调用悄悄导向错误模型。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal, Mapping

from ams.errors import SchemaValidationError

EmbeddingPrefixScheme = Literal["none", "typed"]
EntityScopeLevel = Literal["tenant", "user"]
QueryExtractorKind = Literal["llm", "ner_model"]
QueryClassifierKind = Literal["llm", "classifier"]

ENV_PREFIX = "AMS_"


@dataclass(frozen=True, slots=True)
class Config:
    # ---- 存储（§9.2，ADR-0001：SQLite + sqlite-vec）----
    db_path: str = "ams.sqlite3"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1024
    embedding_prefix_scheme: EmbeddingPrefixScheme = "none"
    entity_vector_includes_type: bool = True

    # ---- 检索与融合（§7.2、§13.1、组 D 裁决）----
    rrf_k: int = 60
    rrf_w_rule: float = 1.5
    rrf_w_sem: float = 1.0
    rrf_w_bm25: float = 1.0
    rrf_w_ent: float = 0.3
    rrf_overlap_soft_cap_enabled: bool = True
    rrf_overlap_soft_cap_ratio: float = 1.5
    rrf_overlap_trigger_depth: int = 10
    rrf_overlap_trigger_paths: int = 3
    top_n_semantic: int = 50
    top_n_bm25: int = 50
    top_n_entity: int = 50
    top_n_rule: int = 20

    # ---- 注入预算（§7.3、§8.2、§13.4）----
    rule_injection_cap: int = 20
    budget_rule_ratio: float = 0.30
    budget_memory_ratio: float = 0.70

    # ---- 实体链接（§4.5、§13.2）----
    entity_match_threshold: float = 0.85
    entity_match_top_k: int = 3
    entity_scope_level: EntityScopeLevel = "tenant"
    entity_linked_memory_cap: int = 10000
    entity_idf_enabled: bool = True

    # ---- Skill 维护（§6、§13.3、组 C 裁决）----
    solidification_threshold: int = 3
    success_rate_threshold: float = 0.8
    approval_timeout_days: int = 7
    consistency_check_interval: int = 7
    deprecation_retention_days: int = 90

    # ---- 遗忘与衰减（增量改造指令 §2.1、§2.2、§2.4）----
    # 衰减只乘在融合后的最终分数上、只改排序不改召回集；关闭时检索行为与改造前一致。
    decay_enabled: bool = False
    decay_half_life_days: float = 30.0
    decay_access_saturation: float = 5.0
    decay_weight: float = 0.35
    decay_scale_min: float = 0.6
    decay_scale_max: float = 1.0
    # 软删除保留期：超过后物理清除；隐私请求触发的软删除跳过保留期。
    soft_delete_retention_days: int = 30
    # 孤实体保留期必须远大于软删除保留期，否则会误删"即将被恢复"的实体。
    orphan_entity_retention_days: int = 180
    # 批量遗忘影响行数超过该阈值时，首次调用只返回预览，需二次调用确认。
    forget_batch_preview_threshold: int = 50
    # 访问记录入队的自我限流：队列里同类任务到这个数就跳过本次记录，
    # 避免"宿主没有驱动队列"变成"数据库无限增长"。
    access_record_queue_cap: int = 1000
    # 宿主循环的驱动周期：Ams.drain_due() 用它判断"该不该 process_tasks() 了"。
    # 库内不内置定时器，周期由这里声明、由宿主执行。
    task_drain_interval_s: float = 5.0

    # ---- 旁路 LLM（§9.1.4、§13.5）----
    side_llm_endpoint: str = ""
    side_llm_model: str = ""
    side_llm_timeout_ms: int = 30000
    side_llm_max_retries: int = 2
    side_llm_rate_limit: float | None = None

    # ---- 查询侧轻量模型（§9.1.2、§9.1.4）----
    query_entity_extractor: QueryExtractorKind = "ner_model"
    query_task_type_classifier: QueryClassifierKind = "classifier"
    query_llm_endpoint: str = ""
    query_extraction_timeout_ms: int = 500

    # ---- 角色隔离校验（§11 #22）----
    session_llm_endpoint: str = ""

    # ---- 文件系统（§3 存储组件清单）----
    agents_home: str = "~/.agents"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """启动期校验：配置错误必须立刻暴露，不能等到第一次检索。"""
        problems: list[str] = []
        if not str(self.db_path).strip():
            problems.append("db_path 不得为空")
        if self.embedding_dim <= 0:
            problems.append("embedding_dim 必须为正整数")
        if not self.side_llm_endpoint.strip():
            problems.append("side_llm_endpoint 为必填项（§13.5）")
        if not 0.0 <= self.entity_match_threshold <= 1.0:
            problems.append("entity_match_threshold 必须落在 [0, 1]")
        if self.top_n_rule > self.rule_injection_cap:
            problems.append("top_n_rule 不得大于 rule_injection_cap")
        if abs(self.budget_rule_ratio + self.budget_memory_ratio - 1.0) > 1e-6:
            problems.append("budget_rule_ratio 与 budget_memory_ratio 之和必须为 1.0")
        if self.approval_timeout_days <= 0 or self.consistency_check_interval <= 0:
            problems.append("approval_timeout_days 与 consistency_check_interval 必须为正")
        if self.query_extraction_timeout_ms <= 0:
            problems.append("query_extraction_timeout_ms 必须为正")
        # 遗忘与衰减：参数错配会让"温和衰减"变成"把冷记忆压成零"或"永远不清理"。
        if self.decay_half_life_days <= 0:
            problems.append("decay_half_life_days 必须为正")
        if self.decay_access_saturation <= 0:
            problems.append("decay_access_saturation 必须为正")
        if not 0.0 <= self.decay_weight <= 1.0:
            problems.append("decay_weight 必须落在 [0, 1]")
        if not 0.0 < self.decay_scale_min <= self.decay_scale_max <= 1.0:
            problems.append("decay_scale 必须满足 0 < min <= max <= 1")
        if self.soft_delete_retention_days < 0:
            problems.append("soft_delete_retention_days 不得为负")
        if self.orphan_entity_retention_days < 2 * self.soft_delete_retention_days:
            problems.append(
                "orphan_entity_retention_days 必须远大于 soft_delete_retention_days（至少 2 倍）"
            )
        if self.forget_batch_preview_threshold <= 0:
            problems.append("forget_batch_preview_threshold 必须为正")
        if self.access_record_queue_cap <= 0:
            problems.append("access_record_queue_cap 必须为正（0 会让访问记录永远跳过）")
        if self.task_drain_interval_s <= 0:
            problems.append("task_drain_interval_s 必须为正（0 会让宿主每次都判为到期）")
        if self.query_entity_extractor == "llm" and not self.query_llm_endpoint.strip():
            problems.append("query_entity_extractor=llm 时必须配置 query_llm_endpoint")
        # §9.1.3 / §11 #22：旁路与查询侧都不得指向会话 LLM 端点。
        session = self.session_llm_endpoint.strip()
        if session:
            if self.side_llm_endpoint.strip() == session:
                problems.append("side_llm_endpoint 不得与会话 LLM 端点相同")
            if self.query_llm_endpoint.strip() == session:
                problems.append("query_llm_endpoint 不得与会话 LLM 端点相同")
        if problems:
            raise SchemaValidationError("配置校验失败：" + "；".join(problems), problems=problems)

    @property
    def agents_home_path(self) -> Path:
        return Path(self.agents_home).expanduser()

    def with_overrides(self, **overrides: Any) -> "Config":
        return replace_config(self, **overrides)


def _coerce(name: str, value: Any, template: Any) -> Any:
    """按默认值的类型转换外部来源（YAML / 环境变量）的取值。"""
    if value is None:
        return None
    if isinstance(template, bool):
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in {"1", "true", "yes", "on"}:
            return True
        if text in {"0", "false", "no", "off"}:
            return False
        raise SchemaValidationError(f"{name} 需要布尔值，收到 {value!r}")
    if isinstance(template, int) and not isinstance(template, bool):
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise SchemaValidationError(f"{name} 需要整数，收到 {value!r}") from exc
    if isinstance(template, float):
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise SchemaValidationError(f"{name} 需要浮点数，收到 {value!r}") from exc
    return value if isinstance(value, str) else str(value)


def _known_fields() -> dict[str, Any]:
    return {spec.name: spec.default for spec in fields(Config)}


def from_mapping(overrides: Mapping[str, Any]) -> Config:
    defaults = _known_fields()
    unknown = sorted(set(overrides) - set(defaults))
    if unknown:
        raise SchemaValidationError(f"未知配置项：{', '.join(unknown)}", unknown=unknown)
    kwargs = {name: _coerce(name, value, defaults[name]) for name, value in overrides.items()}
    return Config(**kwargs)


def replace_config(base: Config, **overrides: Any) -> Config:
    payload = {spec.name: getattr(base, spec.name) for spec in fields(Config)}
    unknown = sorted(set(overrides) - set(payload))
    if unknown:
        raise SchemaValidationError(f"未知配置项：{', '.join(unknown)}", unknown=unknown)
    payload.update(overrides)
    return Config(**payload)


def load(
    yaml_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    **overrides: Any,
) -> Config:
    """按「YAML → 环境变量 → overrides」的顺序合并配置。"""
    merged: dict[str, Any] = {}
    if yaml_path is not None:
        import yaml  # 延迟导入：只有加载 YAML 时才需要

        with open(yaml_path, encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise SchemaValidationError("YAML 配置文件顶层必须是映射")
        merged.update(loaded)

    source_env = os.environ if env is None else env
    defaults = _known_fields()
    for name in defaults:
        key = f"{ENV_PREFIX}{name.upper()}"
        if key in source_env:
            merged[name] = source_env[key]

    merged.update(overrides)
    return from_mapping(merged)
