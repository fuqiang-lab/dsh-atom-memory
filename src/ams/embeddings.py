"""嵌入文本构造与批量编码（说明书 §4.5.2、§11 #10）。

§4.5.2 的硬约束：实体向量与记忆向量必须**同模型 + 同前缀方案**。
本模块是唯一构造待编码文本的地方，避免"实体加前缀而记忆不加"的偏移。
方案（二选一，全系统统一）：

- ``none``：两边都不加前缀，直接编码原文；
- ``typed``：实体加 ``"entity: "``，记忆加 ``"fact: "``。

短文本补偿：实体默认把 ``entity_type`` 拼进编码文本（``"tool: kubectl"``），
由 ``entity_vector_includes_type`` 控制，同样必须全系统统一。
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from ams.config import Config
from ams.errors import SchemaValidationError

ENTITY_PREFIX = "entity: "
MEMORY_PREFIX = "fact: "


@runtime_checkable
class EmbeddingProvider(Protocol):
    """嵌入模型适配器。实体与记忆共用同一个实例（§4.5.2）。"""

    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """批量编码，返回与 ``texts`` 等长的向量列表。"""
        ...


def memory_text(text: str, config: Config) -> str:
    """记忆中用于产生向量的文本（不含分词结果，分词只服务 BM25）。"""
    return MEMORY_PREFIX + text if config.embedding_prefix_scheme == "typed" else text


def entity_text(canonical_name: str, entity_type: str, config: Config) -> str:
    base = (
        f"{entity_type}: {canonical_name}"
        if config.entity_vector_includes_type
        else canonical_name
    )
    return ENTITY_PREFIX + base if config.embedding_prefix_scheme == "typed" else base


def embed_texts(
    provider: EmbeddingProvider,
    texts: Sequence[str],
    dim: int,
    *,
    field: str = "embedding",
) -> list[list[float]]:
    """批量编码并做数量/维度校验（§11 #10：数量不匹配是静默错位的常见来源）。

    批量结果异常时逐条降级重试一次；单条仍失败则抛 SchemaValidationError。
    """
    if not texts:
        return []
    batch = provider.embed(texts)
    if len(batch) == len(texts) and all(len(vector) == dim for vector in batch):
        return batch

    # 批量不可信：逐条重编码，定位问题条目。
    result: list[list[float]] = []
    for index, text in enumerate(texts):
        single = provider.embed([text])
        if len(single) != 1 or len(single[0]) != dim:
            raise SchemaValidationError(
                f"{field} 维度或数量异常：期望 {dim} 维，实际 {[len(v) for v in single]}",
                index=index,
                text=text[:50],
            )
        result.append(single[0])
    return result


def embed_one(provider: EmbeddingProvider, text: str, dim: int, *, field: str = "embedding") -> list[float]:
    return embed_texts(provider, [text], dim, field=field)[0]
