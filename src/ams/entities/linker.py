"""写入侧实体链接编排（说明书 §5.1 步骤 5–7、§4.5.2、§4.5.3）。

一次 ``link`` 完成的动作：

1. 旁路 LLM 抽取实体（§4.5.1）；
2. 每个实体按 §4.5.2 生成向量（与记忆同模型、同前缀方案）；
3. 在 entities 集合中做 scope 内 top-k 检索，**所有** ≥ 阈值的候选全部命中并追加链接
   （§4.5.3：不是只取 top-1）；
4. 无候选超过阈值 → 创建新实体，``linked_memory_ids`` 初始化为本记忆，``mention_count=1``；
5. 把记忆的 ``entity_link_status`` 置为 ``linked``；抽取/编码失败则置 ``skipped`` 并返回原因，
   **不阻塞事实写入**（§5.1 约束）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ams.config import Config
from ams.embeddings import EmbeddingProvider, embed_one, entity_text
from ams.entities.extract import extract_entities
from ams.entities.store import EntityStore
from ams.errors import LLMUnavailableError, SchemaValidationError
from ams.llm.provider import SideLLM
from ams.scope import Scope
from ams.storage.db import Database

LinkStatus = Literal["linked", "skipped"]

# §12.1 要求「相似度恰好等于阈值时视为命中」；浮点比较给一个极小容差，
# 否则 0.85 这类边界值会因 0.8499999999 而判为未命中。
_THRESHOLD_EPSILON = 1e-9


@dataclass(slots=True)
class LinkResult:
    memory_id: str
    status: LinkStatus
    entity_ids: list[str] = field(default_factory=list)
    created_entity_ids: list[str] = field(default_factory=list)
    reason: str | None = None


class EntityLinker:
    def __init__(
        self,
        db: Database,
        config: Config,
        side_llm: SideLLM,
        embeddings: EmbeddingProvider,
        store: EntityStore | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self.side_llm = side_llm
        self.embeddings = embeddings
        self.store = store or EntityStore(db, config)

    # ------------------------------------------------------------ 对外入口

    def link(self, memory_id: str, text: str, scope: Scope) -> LinkResult:
        """为一条已写入的记忆补挂实体链接（§5.1 步骤 5–7）。"""
        if self._memory_exists(memory_id) is False:
            raise SchemaValidationError("记忆不存在，无法链接实体", memory_id=memory_id)

        try:
            mentions = extract_entities(self.side_llm, text, self.config)
        except (LLMUnavailableError, SchemaValidationError) as exc:
            return self._mark_skipped(memory_id, f"entity_extraction_failed: {exc}")

        entity_ids: list[str] = []
        created: list[str] = []
        for mention in mentions:
            try:
                vector = self._entity_vector(mention.canonical_name, mention.entity_type)
            except SchemaValidationError as exc:
                # 向量维度/数量异常属于配置问题，不应把已链接的部分一起丢掉。
                return self._mark_skipped(memory_id, f"entity_embedding_failed: {exc}")

            hits = [
                candidate
                for candidate in self.store.candidates(scope, vector)
                if candidate.similarity + _THRESHOLD_EPSILON >= self.config.entity_match_threshold
            ]
            if hits:
                for candidate in hits:  # 全部命中，不是只取 top-1
                    self.store.append_link(candidate.entity.id, memory_id)
                    entity_ids.append(candidate.entity.id)
                continue

            record, outcome = self.store.create_or_append(
                scope, mention.canonical_name, mention.entity_type, vector, memory_id
            )
            entity_ids.append(record.id)
            if outcome == "created":
                created.append(record.id)

        self._set_status(memory_id, "linked")
        return LinkResult(
            memory_id=memory_id,
            status="linked",
            entity_ids=_dedupe(entity_ids),
            created_entity_ids=created,
        )

    # ------------------------------------------------------------ 内部

    def _entity_vector(self, canonical_name: str, entity_type: str) -> list[float]:
        text = entity_text(canonical_name, entity_type, self.config)
        return embed_one(self.embeddings, text, self.config.embedding_dim, field="entity_vector")

    def _memory_exists(self, memory_id: str) -> bool:
        return self.db.scalar("SELECT 1 FROM memories WHERE id = ?", (memory_id,)) is not None

    def _set_status(self, memory_id: str, status: LinkStatus) -> None:
        self.db.write("UPDATE memories SET entity_link_status = ? WHERE id = ?", (status, memory_id))

    def _mark_skipped(self, memory_id: str, reason: str) -> LinkResult:
        self._set_status(memory_id, "skipped")
        return LinkResult(memory_id=memory_id, status="skipped", reason=reason)


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result
