"""查询侧轻量模型的调用与降级（说明书 §7.1.1、§7.1.2、§9.1.2、组 D 裁决 D5）。

两处调用都在**同步检索路径**上，因此必须有超时与降级：

- 查询实体抽取失败/超时 → ``Q_ents = ∅``，只走语义路与 BM25 路；
- ``task_type`` 推断失败/超时 → ``task_type = None``，规则路只按 tags 匹配。

降级结果写进 ``degraded: list[str]``（不再是单个布尔），各来源追加各自的码，
互不覆盖。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Callable

from ams.config import Config
from ams.entities.extract import EntityMention

DEGRADED_ENTITY_TIMEOUT = "entity_extraction_timeout"
DEGRADED_ENTITY_FAILED = "entity_extraction_failed"
DEGRADED_TASK_TYPE_TIMEOUT = "task_type_inference_timeout"
DEGRADED_TASK_TYPE_FAILED = "task_type_inference_failed"


@dataclass(slots=True)
class QuerySignals:
    entities: list[EntityMention] = field(default_factory=list)
    task_type: str | None = None
    degraded: list[str] = field(default_factory=list)


def _call_with_timeout(
    fn: Callable[[], Any], timeout_ms: int
) -> tuple[Any, str | None]:
    """在独立线程里执行并限时；超时/异常都转成降级码，不阻塞检索。"""
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=max(1, timeout_ms) / 1000.0), None
    except FutureTimeout:
        return None, "timeout"
    except Exception:
        return None, "failed"
    finally:
        executor.shutdown(wait=False)


def extract_signals(model: Any | None, config: Config, query: str) -> QuerySignals:
    """取查询侧的两类信号；模型缺失时等价于全部降级为"不抽取"。"""
    signals = QuerySignals()
    if model is None or not query.strip():
        return signals

    timeout_ms = config.query_extraction_timeout_ms

    entities, failure = _call_with_timeout(lambda: model.extract_entities(query), timeout_ms)
    if failure == "timeout":
        signals.degraded.append(DEGRADED_ENTITY_TIMEOUT)
    elif failure == "failed":
        signals.degraded.append(DEGRADED_ENTITY_FAILED)
    elif entities:
        signals.entities = list(entities)

    task_type, failure = _call_with_timeout(lambda: model.infer_task_type(query), timeout_ms)
    if failure == "timeout":
        signals.degraded.append(DEGRADED_TASK_TYPE_TIMEOUT)
    elif failure == "failed":
        signals.degraded.append(DEGRADED_TASK_TYPE_FAILED)
    elif isinstance(task_type, str) and task_type.strip():
        signals.task_type = task_type.strip()

    return signals
