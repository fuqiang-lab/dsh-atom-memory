"""L5 retrieval tests: fusion, fencing, state rules, and the deep path.

The failure modes this file exists to catch all look like success from the outside: a
fenced query that returns another project's fact looks like good recall, a superseded
fact ranked first looks like a hit, and a tombstone silently dropped looks like "no
memory" instead of "deleted memory".
"""

from __future__ import annotations

import pytest

from ams.dedup import normalize_slot
from ams.index import Indexer
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.retrieve import (
    EXPANDABLE_EDGES,
    RRF_K,
    RetrievalBudget,
    Retriever,
    _rrf,
)
from ams.storage.db import Database
from ams.store import FactStore, build_fact, record_edge


class _Embedder:
    """Feature-hash bag-of-words embedder: deterministic, dependency-free.

    A character histogram was the obvious cheap stand-in and it is wrong for these
    tests: every Chinese sentence lands in the same region of the space, so the vector
    path votes for unrelated facts and a direct path's precision cannot be measured.
    Hashing *tokens* keeps unrelated statements far apart.

    The dimension is 1024 rather than 64 so that hash collisions between unrelated
    tokens are rare: at 64 buckets a shared bucket is common enough to give unrelated
    sentences a cosine similarity above the retrieval floor, which would make these
    tests measure the hash function instead of the retriever.
    """

    dim = 1024

    def __call__(self, texts):
        from ams.text import tokenize

        out = []
        for text in texts:
            vector = [0.0] * self.dim
            for token in tokenize(text):
                bucket = hash_token(token)
                vector[bucket] += 1.0
            norm = sum(v * v for v in vector) ** 0.5 or 1.0
            out.append([v / norm for v in vector])
        return out


def hash_token(token: str) -> int:
    """Stable across processes, unlike ``hash()``, so index and query agree."""
    import zlib

    return zlib.crc32(token.encode("utf-8")) % _Embedder.dim


@pytest.fixture()
def store() -> FactStore:
    database = Database.in_memory()
    database.migrate()
    return FactStore(database)


def _flat(retriever: Retriever) -> Retriever:
    """The same retriever with the fast path as its default.

    Since ``search(depth=-1)`` runs at ``budget.depth`` (1), a bare ``search(...)`` is
    no longer guaranteed flat. Tests about the *fast* path have to say so, and a shared
    budget keeps them from each growing their own copy of the constants.
    """
    return Retriever(
        retriever.store,
        indexer=retriever.indexer,
        reranker=retriever.reranker,
        budget=RetrievalBudget(depth=0),
        clock=retriever._clock,
    )


@pytest.fixture()
def retriever(store: FactStore) -> Retriever:
    indexer = Indexer(store, embedder=_Embedder())
    indexer.repair()
    return Retriever(store, indexer=indexer)


def _add(
    store: FactStore,
    statement: str,
    *,
    project_id: str = "p1",
    subject: str = "s",
    predicate: str | None = None,
    object_: str | None = None,
    anchors=(),
    day: str = "2026-12-08",
    attribution: AttributedTo = AttributedTo.USER,
    validity_state: str | None = None,
) -> str:
    fact = build_fact(
        statement=statement,
        sources=(
            FactSource(
                file_path="sessions/s1.md",
                block_id=f"b-{abs(hash(statement)) % 10**8}",
                block_hash="h",
                char_start=0,
                char_end=max(1, len(statement)),
            ),
        ),
        project_id=project_id,
        fact_type=FactType.PLAN,
        attributed_to=attribution,
        subject=subject,
        predicate=predicate if predicate is not None else f"pred-{abs(hash(statement)) % 10**8}",
        object_=object_ if object_ is not None else statement,
        valid_from=day,
        entity_anchors=anchors,
    )
    result = store.add(fact)
    if validity_state == "superseded":
        store.db.connection.execute(
            "UPDATE facts SET validity = 'superseded' WHERE id = ?", (result.fact.fact_id,)
        )
    if validity_state == "tombstoned":
        store.db.connection.execute(
            "UPDATE facts SET visibility = 'tombstoned' WHERE id = ?", (result.fact.fact_id,)
        )
    return result.fact.fact_id


# ------------------------------------------------------------------------- RRF


def test_rrf_rewards_agreement_across_paths() -> None:
    fused = _rrf({"a": ["x", "y"], "b": ["y", "z"]})
    # "y" appears in both paths, so it must outrank "x" which appears in one.
    assert list(fused)[0] == "y"


def test_rrf_uses_the_documented_constant() -> None:
    fused = _rrf({"a": ["x"]})
    assert fused["x"].score == pytest.approx(1.0 / (RRF_K + 1))


def test_rrf_with_a_single_path_is_rank_order() -> None:
    fused = _rrf({"fts": ["x", "y", "z"]})
    assert list(fused) == ["x", "y", "z"]


def test_rrf_tolerates_an_empty_path() -> None:
    assert _rrf({"fts": [], "entity": ["x"]})["x"].paths == ("entity",)


# ------------------------------------------------------------------- fast path


def test_fast_path_returns_the_matching_fact(store, retriever) -> None:
    fact_id = _add(store, "插件计划周四上线", anchors=("插件",))
    retriever.indexer.repair()

    result = _flat(retriever).search("插件上线", project_id="p1")
    assert [hit.fact_id for hit in result.hits] == [fact_id]
    assert result.hits[0].rank == 1


def test_result_records_which_paths_voted(store, retriever) -> None:
    _add(store, "插件计划周四上线", anchors=("插件",))
    retriever.indexer.repair()

    result = _flat(retriever).search("插件上线", project_id="p1")
    paths = result.hits[0].paths
    assert "fts" in paths
    assert result.path_sizes["fts"] >= 1


def test_project_fence_is_applied_before_ranking(store, retriever) -> None:
    mine = _add(store, "插件计划周四上线", project_id="p1", anchors=("插件",))
    _add(store, "插件计划周四上线", project_id="p2", subject="other", anchors=("插件",))
    retriever.indexer.repair()

    result = _flat(retriever).search("插件上线", project_id="p1")
    assert [hit.fact_id for hit in result.hits] == [mine]


def test_unfenced_search_sees_both_projects(store, retriever) -> None:
    """``None`` is a decision, not an omission: it has to be written down."""
    _add(store, "插件计划周四上线", project_id="p1", anchors=("插件",))
    _add(store, "插件计划周四上线", project_id="p2", subject="other", anchors=("插件",))
    retriever.indexer.repair()

    result = _flat(retriever).search("插件上线", None)
    assert len(result.hits) == 2


def test_project_id_is_required(store, retriever) -> None:
    """Invariant 4: the project is the *default* fence, so forgetting it must not search all."""
    with pytest.raises(TypeError):
        _flat(retriever).search("插件上线")  # type: ignore[call-arg]


def test_slot_path_still_answers_without_any_index(store) -> None:
    """Degraded mode: no embedder, no FTS entry, and the answer must still exist."""
    fact_id = _add(store, "调度器改用 grpc", subject="调度器", object_="grpc")
    # Deliberately do not index: the slot path is the fallback.
    retriever = Retriever(store, indexer=None)

    result = _flat(retriever).search(normalize_slot("调度器"), project_id="p1")
    assert fact_id in [hit.fact_id for hit in result.hits]
    assert result.degraded == ("vector",)


def test_limit_caps_the_returned_hits(store, retriever) -> None:
    for index in range(8):
        _add(store, f"插件计划第{index}次上线", subject=f"插件{index}", anchors=("插件",))
    retriever.indexer.repair()

    assert len(_flat(retriever).search("插件上线", project_id="p1", limit=3).hits) == 3


def test_empty_query_does_not_crash(store, retriever) -> None:
    _add(store, "插件计划周四上线")
    retriever.indexer.repair()
    result = _flat(retriever).search("   ", project_id="p1")
    assert result.hits == []


def test_elapsed_time_is_reported(store, retriever) -> None:
    _add(store, "插件计划周四上线")
    retriever.indexer.repair()
    assert _flat(retriever).search("插件", project_id="p1").elapsed_ms >= 0.0


# --------------------------------------------------------------- state pruning


def test_superseded_fact_is_not_primary_evidence(store, retriever) -> None:
    _add(store, "插件计划周四上线", subject="插件", validity_state="superseded")
    retriever.indexer.repair()

    assert _flat(retriever).search("插件上线", project_id="p1").hits == []


def test_superseded_fact_can_be_recalled_as_history(store, retriever) -> None:
    old = _add(store, "插件计划周四上线", subject="插件", validity_state="superseded")
    new = _add(store, "插件计划周五上线", subject="插件", object_="周五")
    retriever.indexer.repair()

    result = _flat(retriever).search("插件上线", project_id="p1", include_superseded=True)
    ids = [hit.fact_id for hit in result.hits]
    assert old in ids
    # History is demoted below every live hit, never mixed in by score alone. Asserted as
    # "after the live hit", not "second": the rerank stage reorders the pool by freshness,
    # so a fixed position would encode today's freshness of the fixture's ``day``.
    assert ids.index(new) < ids.index(old)
    old_hit = next(hit for hit in result.hits if hit.fact_id == old)
    assert "superseded" in old_hit.paths


def test_tombstone_is_reported_not_served(store, retriever) -> None:
    fact_id = _add(store, "插件计划周四上线", subject="插件", validity_state="tombstoned")
    retriever.indexer.repair()

    result = _flat(retriever).search("插件上线", project_id="p1")
    assert fact_id not in [hit.fact_id for hit in result.hits]
    assert fact_id in result.tombstones


def test_expired_fact_is_skipped(store, retriever) -> None:
    fact_id = _add(store, "插件计划周四上线", subject="插件")
    store.db.connection.execute(
        "UPDATE facts SET valid_to = '2020-01-01T00:00:00Z' WHERE id = ?", (fact_id,)
    )
    retriever.indexer.repair()

    assert _flat(retriever).search("插件上线", project_id="p1").hits == []


# ------------------------------------------------------------------- deep path


def test_expansion_adds_a_neighbour(store) -> None:
    # The neighbour must not be reachable by any direct path, or the test would be
    # measuring the slot/entity recall while claiming to measure expansion.
    seed = _add(store, "调度器改用 grpc", subject="调度器", object_="grpc")
    neighbour = _add(store, "proto 定义需要评审", subject="proto", predicate="需评审", object_="评审")
    record_edge(store, src_fact=seed, dst_fact=neighbour, etype="depends_on")

    indexer = Indexer(store, embedder=_Embedder())
    indexer.repair()
    retriever = Retriever(store, indexer=indexer)

    flat = _flat(retriever).search("调度器", project_id="p1")
    deep = retriever.search("调度器", project_id="p1", depth=1)
    assert neighbour not in [hit.fact_id for hit in flat.hits]
    assert neighbour in [hit.fact_id for hit in deep.hits]


def test_expansion_never_outranks_its_seed(store) -> None:
    seed = _add(store, "调度器改用 grpc", subject="调度器", object_="grpc")
    neighbour = _add(store, "proto 定义需要评审", subject="proto", predicate="需评审", object_="评审")
    record_edge(store, src_fact=seed, dst_fact=neighbour, etype="depends_on")

    indexer = Indexer(store, embedder=_Embedder())
    indexer.repair()
    result = Retriever(store, indexer=indexer).search("调度器", project_id="p1", depth=1)

    ids = [hit.fact_id for hit in result.hits]
    assert ids.index(seed) < ids.index(neighbour)
    expanded = next(hit for hit in result.hits if hit.fact_id == neighbour)
    assert expanded.expanded_from == seed
    assert expanded.paths == ("edge:depends_on",)


def test_contradiction_edges_are_not_expanded(store) -> None:
    """A contradiction must be co-presented as an alternative, not folded into context."""
    assert "contradicts" not in EXPANDABLE_EDGES

    seed = _add(store, "插件计划周四上线", subject="插件", predicate="上线时间", object_="周四")
    other = _add(store, "镜像站迁移完成", subject="镜像站", predicate="状态", object_="完成")
    record_edge(store, src_fact=seed, dst_fact=other, etype="contradicts")

    indexer = Indexer(store, embedder=_Embedder())
    indexer.repair()
    result = Retriever(store, indexer=indexer).search("插件", project_id="p1", depth=1)
    assert other not in [hit.fact_id for hit in result.hits]


def test_expansion_respects_the_project_fence(store) -> None:
    seed = _add(store, "调度器改用 grpc", project_id="p1", subject="调度器", object_="grpc")
    foreign = _add(
        store, "proto 定义需要评审", project_id="p2", subject="proto", predicate="需评审", object_="评审"
    )
    record_edge(store, src_fact=seed, dst_fact=foreign, etype="depends_on")

    indexer = Indexer(store, embedder=_Embedder())
    indexer.repair()
    result = Retriever(store, indexer=indexer).search("调度器", project_id="p1", depth=1)
    assert foreign not in [hit.fact_id for hit in result.hits]


def test_expansion_does_not_duplicate_a_direct_hit(store) -> None:
    a = _add(store, "调度器改用 grpc", subject="调度器", object_="grpc")
    b = _add(store, "调度器迁移计划", subject="调度器迁移", object_="计划")
    record_edge(store, src_fact=a, dst_fact=b, etype="refines")

    indexer = Indexer(store, embedder=_Embedder())
    indexer.repair()
    result = Retriever(store, indexer=indexer).search("调度器", project_id="p1", depth=1)
    ids = [hit.fact_id for hit in result.hits]
    assert len(ids) == len(set(ids))


def test_every_hit_carries_its_fact(store) -> None:
    """A hit without its fact is unrenderable — the caller would crash on pack."""
    seed = _add(store, "调度器改用 grpc", subject="调度器", object_="grpc")
    neighbour = _add(store, "proto 定义需要评审", subject="proto", predicate="需评审", object_="评审")
    record_edge(store, src_fact=seed, dst_fact=neighbour, etype="depends_on")

    indexer = Indexer(store, embedder=_Embedder())
    indexer.repair()
    result = Retriever(store, indexer=indexer).search("调度器", project_id="p1", depth=1)

    assert result.hits
    for hit in result.hits:
        assert hit.fact is not None, f"hit {hit.fact_id} has no fact"
        assert hit.fact.fact_id == hit.fact_id
    assert [hit.rank for hit in result.hits] == list(range(1, len(result.hits) + 1))