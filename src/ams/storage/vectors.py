"""向量编解码与相似度（说明书 §4.5.2、§9.2、组 B 裁决 B1）。

两套载体共用同一份 embedding：
- 主表 ``vector`` BLOB：小端 float32，供 sqlite-vec 不可用时的应用层余弦，
  也是重建 ``vec_*`` 索引的唯一来源；
- sqlite-vec 的 ``vec0`` 索引：``as_vec_literal`` 生成其 MATCH 需要的文本字面量。
"""

from __future__ import annotations

import math
import struct
from typing import Iterable, Sequence

from ams.errors import SchemaValidationError


def encode(vector: Iterable[float]) -> bytes:
    values = [float(value) for value in vector]
    return struct.pack(f"<{len(values)}f", *values)


def decode(blob: bytes | memoryview) -> list[float]:
    raw = bytes(blob)
    if len(raw) % 4 != 0:
        raise SchemaValidationError(f"向量 BLOB 长度 {len(raw)} 不是 float32 的整数倍")
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def validate_dim(vector: Sequence[float], dim: int, *, field: str = "vector") -> None:
    """维度不一致会让 sqlite-vec 与余弦计算同时失效，必须在写入前拦住。"""
    if len(vector) != dim:
        raise SchemaValidationError(
            f"{field} 维度不符：期望 {dim}，实际 {len(vector)}", dim=dim, actual=len(vector)
        )


def as_vec_literal(vector: Iterable[float]) -> str:
    """sqlite-vec 的 MATCH 参数格式：``'[0.1,0.2,...]'``。"""
    return "[" + ",".join(f"{float(value):.7g}" for value in vector) + "]"


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """余弦相似度；任一侧为零向量时返回 0.0（而不是 NaN）。"""
    if len(left) != len(right):
        raise SchemaValidationError(
            f"余弦计算维度不一致：{len(left)} vs {len(right)}",
            left=len(left),
            right=len(right),
        )
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return dot / (math.sqrt(left_norm) * math.sqrt(right_norm))


def distance_to_similarity(distance: float, metric: str = "cosine") -> float:
    """sqlite-vec 返回距离；本系统统一用余弦，故相似度 = 1 - distance。"""
    if metric != "cosine":
        raise SchemaValidationError(f"暂不支持的度量：{metric}", metric=metric)
    return 1.0 - float(distance)
