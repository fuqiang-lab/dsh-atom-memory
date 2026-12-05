"""真实数据评测的共享装配层。

把 ``tests/fixtures/real_memory_sample.json`` 还原成一个可检索的 AMS 实例：

- episode → ``memories(memory_type=atomic_fact, vector=原库 256 维向量)``
- entity  → ``entities(vector=原库 256 维向量)``
- 嵌入前缀方案按「方案 A：两边都不加前缀」对齐源系统（说明书 §4.5.2）
- 查询向量必须有来源：``FakeEmbeddings`` 只认已登记的文本，未登记直接报错，
  避免评测因为"随便返回一个向量"而静默失真
"""

from __future__ import annotations

import base64
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from ams.config import Config
from ams.entities.store import EntityStore
from ams.memories.store import MemoryStore, memory_hash
from ams.scope import Scope
from ams.service import Ams
from ams.storage import vec_index
from ams.storage.vectors import encode as encode_floats
from ams.text.tokenize import lemmatize

FIXTURE = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "real_memory_sample.json"
TENANT = "bench"
ENTITY_TYPE = "other"


def decode(base64_vector: str) -> list[float]:
    raw = base64.b64decode(base64_vector)
    count = len(raw) // 4
    return list(struct.unpack(f"<{count}f", raw))


class FakeEmbeddings:
    """按登记表返回向量；未登记文本直接失败，杜绝"兜底向量"污染评测。"""

    def __init__(self, table: dict[str, list[float]], dim: int) -> None:
        self.table = table
        self.dim = dim
        self.misses: list[str] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        result: list[list[float]] = []
        for text in texts:
            vector = self.table.get(text)
            if vector is None:
                self.misses.append(text[:80])
                raise KeyError(f"未登记向量的文本：{text[:60]}")
            result.append(list(vector))
        return result


@dataclass
class Bench:
    ams: Ams
    config: Config
    embeddings: FakeEmbeddings
    episodes: list[dict]
    entities: list[dict]
    links: list[dict]

    @property
    def by_id(self) -> dict[str, dict]:
        return {episode["memory_id"]: episode for episode in self.episodes}

    def scope(self, episode: dict) -> Scope:
        return Scope(tenant_id=TENANT, project_id=episode["project_id"])

    def entity_names(self) -> list[str]:
        return [entity["name"] for entity in self.entities]


def load_fixture(path: Path = FIXTURE) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"缺少评测样本：{path}（先运行 python bench/extract_real_fixture.py）")
    return json.loads(path.read_text(encoding="utf-8"))


def build_bench(tmp_path: Path, fixture: dict | None = None) -> Bench:
    data = fixture or load_fixture()
    dim = int(data["embedding_dim"])

    config = Config(
        db_path=str(tmp_path / "bench.sqlite3"),
        embedding_dim=dim,
        embedding_prefix_scheme="none",      # 与源系统同方案（§4.5.2 方案 A）
        entity_vector_includes_type=False,
        side_llm_endpoint="http://bench.local/side",
        side_llm_model="bench",
        agents_home=str(tmp_path / ".agents"),
    )

    table: dict[str, list[float]] = {}
    for episode in data["episodes"]:
        table[episode["summary"]] = decode(episode["vector"])
    for entity in data["entities"]:
        table[entity["name"]] = decode(entity["vector"])

    embeddings = FakeEmbeddings(table, dim)
    ams = Ams(config, side_llm=_UnusedLLM(), embeddings=embeddings)
    _import_episodes(ams, data["episodes"])
    _import_entities(ams, data["entities"])

    return Bench(
        ams=ams,
        config=config,
        embeddings=embeddings,
        episodes=data["episodes"],
        entities=data["entities"],
        links=data.get("links", []),
    )


class _UnusedLLM:
    """评测不需要旁路 LLM；被调用即说明某条路径越界了。"""

    def complete_json(self, *, system: str, user: str, timeout_ms: int):  # pragma: no cover
        raise AssertionError(f"评测期间不应调用旁路 LLM：{system[:40]}")


def _import_episodes(ams: Ams, episodes: Iterable[dict]) -> None:
    store = MemoryStore(ams.db, ams.config)
    for episode in episodes:
        scope = Scope(tenant_id=TENANT, project_id=episode["project_id"])
        store.insert_fact(
            scope=scope,
            text=episode["summary"],
            text_lemmatized=lemmatize(episode["summary"]),
            data_hash=memory_hash(episode["summary"]),
            vector=decode(episode["vector"]),
            attributed_to="user",
            memory_id=episode["memory_id"],
        )


def _import_entities(ams: Ams, entities: Iterable[dict]) -> None:
    """实体按空链接导入：链接阶段由评测流程真实执行，而不是预先造好。"""
    from ams.clock import utc_now_iso

    store = EntityStore(ams.db, ams.config)
    for entity in entities:
        vector = decode(entity["vector"])
        now = utc_now_iso()
        ams.db.write(
            "INSERT INTO entities (id, canonical_name, entity_type, tenant_id, user_scope, "
            "linked_memory_ids, mention_count, vector, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, '', '[]', 0, ?, ?, ?) ON CONFLICT DO NOTHING",
            (
                entity["entity_id"],
                entity["name"],
                ENTITY_TYPE,
                TENANT,
                encode_floats(vector),
                now,
                now,
            ),
        )
        vec_index.upsert_entity(ams.db, entity["entity_id"], TENANT, vector)
    assert store is not None


# ------------------------------------------------------------------ 评测用文本工具

def mentions_in(text: str, names: Sequence[str], *, max_matches: int = 8) -> list[str]:
    """把"文本中出现的已知实体名"当作抽取结果（长名优先、互不重叠）。"""
    matched: list[str] = []
    taken: list[tuple[int, int]] = []
    for name in sorted(set(names), key=len, reverse=True):
        if len(name) < 2 or name not in text:
            continue
        start = text.find(name)
        while start != -1:
            end = start + len(name)
            if all(end <= a or start >= b for a, b in taken):
                taken.append((start, end))
                matched.append(name)
                break
            start = text.find(name, start + 1)
        if len(matched) >= max_matches:
            break
    return matched


def terms_in(text: str) -> list[str]:
    return lemmatize(text).split()
