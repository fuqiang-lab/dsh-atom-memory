"""§5.1 原子事实写入管道。

    messages ──▶ 旁路 LLM 抽取（一次调用，一事一条）
              ──▶ memory_hash 去重（scope + hash）
              ──▶ 批量 embedding（与实体同模型、同前缀方案）
              ──▶ 写入 memories（entity_link_status=pending）
              ──▶ EntityLinker 补挂（失败降级 skipped，不阻塞事实写入）

约束（§5.1）：
- 步骤 1 必须使用旁路 LLM，不得复用会话 LLM 的端点、提示词与连接；
- 单次调用完成抽取，不做"抽取 → 判断 UPDATE/DELETE"的多阶段方案；
- 实体链接失败**不得**回滚事实写入。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from ams.config import Config
from ams.embeddings import EmbeddingProvider, embed_texts, memory_text
from ams.entities.linker import EntityLinker
from ams.errors import LLMUnavailableError, SchemaValidationError
from ams.llm.provider import SideLLM
from ams.memories.extract import conversation_text, extract_facts
from ams.memories.store import (
    ATTRIBUTED_TO_VALUES,
    MEMORY_SOURCES,
    MemoryStore,
    memory_hash,
)
from ams.scope import Scope
from ams.storage.db import Database
from ams.text.tokenize import lemmatize


@dataclass(slots=True)
class FactWriteResult:
    """一次写入的可观测结果（用于日志与 §12.2 的端到端断言）。"""

    memory_ids: list[str] = field(default_factory=list)
    extracted: int = 0
    duplicates: int = 0
    link_statuses: dict[str, str] = field(default_factory=dict)

    @property
    def written(self) -> int:
        return len(self.memory_ids)


class FactWriter:
    def __init__(
        self,
        db: Database,
        config: Config,
        side_llm: SideLLM,
        embeddings: EmbeddingProvider,
        linker: EntityLinker | None = None,
        store: MemoryStore | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self.side_llm = side_llm
        self.embeddings = embeddings
        self.store = store or MemoryStore(db, config)
        self.linker = linker or EntityLinker(db, config, side_llm, embeddings)

    # ------------------------------------------------------------ §10.1 接口

    def add_fact(
        self,
        messages: str | Iterable[Any],
        scope: Scope,
        attributed_to: str = "user",
        source: str = "auto",
    ) -> list[str]:
        """§10.1 ``add_fact``：返回本次写入的记忆 ID 列表。"""
        return self.write(messages, scope, attributed_to, source).memory_ids

    # ------------------------------------------------------------ 内部实现

    def write(
        self,
        messages: str | Iterable[Any],
        scope: Scope,
        attributed_to: str = "user",
        source: str = "auto",
    ) -> FactWriteResult:
        self._validate_write(scope, attributed_to, source)
        conversation = conversation_text(messages)
        if not conversation:
            return FactWriteResult()

        # 抽取失败向上抛：没有事实就没有可写入的内容，交由队列重试（§9.1.3 第 4 条）。
        facts = extract_facts(self.side_llm, conversation, self.config)
        return self.write_facts(facts, scope, attributed_to, source)

    def write_facts(
        self,
        facts: Iterable[str],
        scope: Scope,
        attributed_to: str = "user",
        source: str = "auto",
    ) -> FactWriteResult:
        """写入**已抽取**的原子事实，跳过旁路 LLM 抽取步骤。

        宿主（DSH 插件）可以自己完成抽取——例如直接用会话模型——再把事实交给
        AMS，此时入参已是"一事一条"的成品事实。去重、编码、落库、实体链接与
        :meth:`write` 完全一致，因此两条入口写入的记忆不可区分。
        """
        self._validate_write(scope, attributed_to, source)
        normalized = [str(fact).strip() for fact in facts]
        normalized = [fact for fact in normalized if fact]
        result = FactWriteResult(extracted=len(normalized))
        if not normalized:
            return result

        hashes = [memory_hash(fact) for fact in normalized]
        existing = self.store.existing_hashes(scope, hashes)
        pending: list[tuple[str, str]] = []
        for fact, data_hash in zip(normalized, hashes):
            if data_hash in existing:
                result.duplicates += 1
                continue
            existing.add(data_hash)  # 批内同 hash 也只写一条
            pending.append((fact, data_hash))
        if not pending:
            return result

        vectors = embed_texts(
            self.embeddings,
            [memory_text(fact, self.config) for fact, _ in pending],
            self.config.embedding_dim,
            field="memory_vector",
        )

        for (fact, data_hash), vector in zip(pending, vectors):
            memory_id = self.store.insert_fact(
                scope=scope,
                text=fact,
                text_lemmatized=lemmatize(fact),
                data_hash=data_hash,
                vector=vector,
                attributed_to=attributed_to,
                source=source,
            )
            if memory_id is None:  # 并发写入抢先落库
                result.duplicates += 1
                continue
            result.memory_ids.append(memory_id)
            result.link_statuses[memory_id] = self._link(memory_id, fact, scope)
        return result

    def _validate_write(self, scope: Scope, attributed_to: str, source: str) -> None:
        """写入入口共用的枚举与 scope 校验（两条入口行为必须一致）。"""
        if attributed_to not in ATTRIBUTED_TO_VALUES:
            raise SchemaValidationError(
                "attributed_to 不在枚举内",
                value=attributed_to,
                allowed=list(ATTRIBUTED_TO_VALUES),
            )
        if source not in MEMORY_SOURCES:
            raise SchemaValidationError(
                "source 不在枚举内", value=source, allowed=list(MEMORY_SOURCES)
            )
        if not isinstance(scope, Scope):
            raise SchemaValidationError("scope 必须是 Scope 实例", got=type(scope).__name__)

    def _link(self, memory_id: str, fact: str, scope: Scope) -> str:
        """补挂实体链接；除存储故障外一律不影响事实写入（§5.1 约束）。"""
        try:
            return self.linker.link(memory_id, fact, scope).status
        except LLMUnavailableError:
            # linker 内部已把 LLM 失败降级为 skipped，这里是双保险。
            self.store.set_entity_link_status(memory_id, "skipped")
            return "skipped"
        except SchemaValidationError:
            self.store.set_entity_link_status(memory_id, "skipped")
            return "skipped"
