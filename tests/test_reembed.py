"""换 embedding 模型后的全库重算（``Ams.reembed_all``，插件说明书 §13 的迁移入口）。

口径与 ``reindex_entity`` 一致：同一 provider、同一编码文本、同一维度，只是覆盖全库。
这里验证"记忆与实体都被重写成新 provider 的结果"、"正文与 hash 不动"、"分批等价"。
"""

from __future__ import annotations

import pytest

from ams.config import Config
from ams.embeddings import entity_text, memory_text
from ams.scope import Scope
from ams.service import Ams
from ams.storage.vectors import decode

DIM = 8


class SaltedEmbeddings:
    """维度固定、内容确定：换 provider 后同一条记忆的向量必须整体变化。"""

    def __init__(self, dim: int, salt: float) -> None:
        self.dim = dim
        self.salt = salt
        self.calls: list[list[str]] = []

    def embed(self, texts):
        batch = [str(text) for text in texts]
        self.calls.append(batch)
        return [self._one(text) for text in batch]

    def _one(self, text: str) -> list[float]:
        vector = [self.salt]
        for char in text:
            vector.append(float(ord(char) % 23) + self.salt)
            if len(vector) == self.dim:
                break
        return (vector + [0.0] * self.dim)[: self.dim]


def make_config(tmp_path) -> Config:
    return Config(
        db_path=str(tmp_path / "ams.sqlite3"),
        embedding_dim=DIM,
        side_llm_endpoint="http://side.local/v1",
        side_llm_model="side",
        session_llm_endpoint="http://main.local/v1",
    )


@pytest.fixture()
def service(tmp_path):
    config = make_config(tmp_path)
    first = SaltedEmbeddings(DIM, 1.0)
    ams = Ams(config, None, first)
    try:
        yield ams, config, first
    finally:
        ams.close()


def test_reembed_all_rewrites_memories_and_entities(service) -> None:
    ams, config, first = service
    scope = Scope(tenant_id="t", user_id="u", project_id=None)
    receipt = ams.add_facts(["我叫张三。"], scope)
    memory_ids = list(receipt.ids)
    assert memory_ids
    entity = ams.entities.create(
        scope, "张三", "person", first._one(entity_text("张三", "person", config)), memory_ids[0]
    )
    before = {memory_id: ams.memories.vector_of(memory_id) for memory_id in memory_ids}
    text_before = {memory_id: ams.memories.get(memory_id).data for memory_id in memory_ids}
    hash_before = {memory_id: ams.memories.get(memory_id).data_hash for memory_id in memory_ids}

    second = SaltedEmbeddings(DIM, 2.0)
    ams.embeddings = second
    report = ams.reembed_all()

    assert report == {"memories": len(memory_ids), "entities": 1}
    for memory_id in memory_ids:
        record = ams.memories.get(memory_id)
        expected = second._one(memory_text(record.data, config))
        assert pytest.approx(ams.memories.vector_of(memory_id), rel=1e-6) == expected
        assert pytest.approx(before[memory_id], rel=1e-6) != expected
        # 迁移只换向量：正文与去重 hash 必须原地不动。
        assert record.data == text_before[memory_id]
        assert record.data_hash == hash_before[memory_id]

    rows = ams.db.query("SELECT vector FROM entities WHERE id = ?", (entity.id,))
    assert pytest.approx(decode(rows[0]["vector"]), rel=1e-6) == second._one(
        entity_text("张三", "person", config)
    )


def test_reembed_all_is_batched_and_batch_size_does_not_change_the_result(service) -> None:
    ams, _config, _first = service
    scope = Scope(tenant_id="t", user_id="u", project_id=None)
    for text in ("我叫张三。", "我在天津工作。", "我用 Python。"):
        ams.add_facts([text], scope)

    single = SaltedEmbeddings(DIM, 3.0)
    ams.embeddings = single
    ams.reembed_all(batch_size=1)
    assert len(single.calls) >= 3
    one_at_a_time = {row["id"]: decode(row["vector"]) for row in ams.db.query("SELECT id, vector FROM memories")}

    batched = SaltedEmbeddings(DIM, 3.0)
    ams.embeddings = batched
    ams.reembed_all(batch_size=64)
    assert len(batched.calls) <= 2
    for row in ams.db.query("SELECT id, vector FROM memories"):
        assert pytest.approx(decode(row["vector"]), rel=1e-6) == one_at_a_time[row["id"]]


def test_reembed_all_with_an_empty_database_is_a_no_op(service) -> None:
    ams, _config, _first = service
    ams.embeddings = SaltedEmbeddings(DIM, 4.0)
    assert ams.reembed_all() == {"memories": 0, "entities": 0}
