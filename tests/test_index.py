"""L3 index tests: tokenisation, FTS recall, entity postings, vector index, repair.

The tests that matter here are the ones that would pass silently if the index were
wrong: a Chinese query that returns nothing looks exactly like a query with no answer,
and a vector index that returns an out-of-project fact looks exactly like relevance.
"""

from __future__ import annotations

import pytest

from ams.index import Indexer, is_retrievable_state, pack_vector, unpack_vector
from ams.models.fact import AttributedTo, FactType
from ams.storage.db import Database
from ams.store import build_fact
from ams.text import cjk_bigrams, query_tokens, to_fts_query, tokenize

# ---------------------------------------------------------------- tokenisation


def test_cjk_bigrams_keep_adjacency() -> None:
    assert cjk_bigrams("插件计划") == ["插件", "件计", "计划"]


def test_lone_cjk_character_is_itself() -> None:
    # A single character must stay searchable; dropping it would make one-character
    # queries return nothing at all.
    assert cjk_bigrams("改") == ["改"]


def test_tokenize_mixes_scripts_in_order() -> None:
    tokens = tokenize("MySQL 迁移到 PostgreSQL")
    assert tokens[0] == "mysql"
    assert "postgresql" in tokens
    assert tokens.index("迁移") > 0


def test_tokenize_keeps_dotted_versions_whole() -> None:
    assert "v0.1.9" in tokenize("升级到 v0.1.9")
    assert "sqlite-vec" in tokenize("依赖 sqlite-vec")


def test_query_tokens_deduplicate_but_document_tokens_do_not() -> None:
    assert query_tokens("重试 重试") == ["重试"]
    assert tokenize("重试 重试").count("重试") == 2


def test_to_fts_query_quotes_every_token() -> None:
    # Unquoted, "c++" and "v0.1.9" are FTS5 syntax and raise a parse error.
    expression = to_fts_query("c++ 与 v0.1.9")
    assert expression.startswith('"')
    assert '"v0.1.9"' in expression
    assert " OR " in expression


def test_empty_query_yields_empty_expression() -> None:
    assert to_fts_query("") == ""
    assert to_fts_query("   ") == ""


# ------------------------------------------------------------------- vector io


def test_pack_unpack_roundtrip() -> None:
    values = [0.25, -1.5, 3.0]
    assert unpack_vector(pack_vector(values)) == pytest.approx(values)


# --------------------------------------------------------------------- fixtures


@pytest.fixture()
def db() -> Database:
    database = Database.in_memory()
    database.migrate()
    return database


@pytest.fixture()
def store(db: Database):
    from ams.store import FactStore

    return FactStore(db)


def _fact(store, statement: str, *, project_id: str = "p1", anchors=(), day="2026-12-08", subject="s"):
    from ams.models.fact import FactSource

    fact = build_fact(
        statement=statement,
        sources=(
            FactSource(
                file_path="sessions/s1.md",
                block_id="s1-t1-b0",
                block_hash="h",
                char_start=0,
                char_end=len(statement),
            ),
        ),
        project_id=project_id,
        fact_type=FactType.PLAN,
        attributed_to=AttributedTo.USER,
        subject=subject,
        predicate=f"p-{statement}",
        object_=statement,
        valid_from=day,
        entity_anchors=anchors,
    )
    return store.add(fact).fact


# ---------------------------------------------------------------- FTS behaviour


def test_chinese_query_finds_the_fact(store) -> None:
    """The whole reason for bigram tokenisation: raw CJK is one unindexable token."""
    fact = _fact(store, "插件计划周四上线")
    indexer = Indexer(store)
    indexer.index_fact(fact)

    hits = indexer.search_fts(to_fts_query("插件上线"))
    assert [hit[0] for hit in hits] == [fact.fact_id]


def test_fts_ranks_exact_subject_over_unrelated(store) -> None:
    target = _fact(store, "调度器改用 grpc 传输", subject="调度器")
    _fact(store, "数据库改用 wal 模式", subject="数据库")
    indexer = Indexer(store)
    indexer.index_many(store.db.connection.execute("SELECT id FROM facts").fetchall() and
                       [store.get(row["id"]) for row in store.db.connection.execute("SELECT id FROM facts")])

    hits = indexer.search_fts(to_fts_query("grpc 传输"))
    assert hits[0][0] == target.fact_id


def test_fts_project_filter_is_applied(store) -> None:
    mine = _fact(store, "插件计划周四上线", project_id="p1")
    _fact(store, "插件计划周四上线", project_id="p2", subject="other")
    indexer = Indexer(store)
    indexer.index_many(
        [store.get(row["id"]) for row in store.db.connection.execute("SELECT id FROM facts")]
    )

    fenced = indexer.search_fts(to_fts_query("插件上线"), project_id="p1")
    assert [hit[0] for hit in fenced] == [mine.fact_id]

    unfenced = indexer.search_fts(to_fts_query("插件上线"))
    assert len(unfenced) == 2


def test_broken_match_expression_does_not_raise(store) -> None:
    fact = _fact(store, "插件计划周四上线")
    Indexer(store).index_fact(fact)
    # A malformed expression must degrade to "no hits from this path", not take down
    # the whole query — the other recall paths still have something to say.
    assert Indexer(store).search_fts('"unbalanced') == []


# ------------------------------------------------------------- entity postings


def test_entity_recall_counts_overlap(store) -> None:
    both = _fact(store, "调度器依赖 grpc", anchors=("调度器", "gRPC"))
    one = _fact(store, "gRPC 版本升级", anchors=("gRPC",), subject="grpc2")
    indexer = Indexer(store)
    indexer.index_many([both, one])

    ranked = indexer.search_entities(["调度器", "gRPC"])
    assert ranked[0] == (both.fact_id, 2.0)
    assert dict(ranked)[one.fact_id] == 1.0


def test_entity_anchors_normalise_on_both_sides(store) -> None:
    """Write and read must use one normalisation, or case differences kill recall."""
    fact = _fact(store, "依赖 gRPC", anchors=("  GRPC ",))
    Indexer(store).index_fact(fact)
    assert [hit[0] for hit in Indexer(store).search_entities(["grpc"])] == [fact.fact_id]


def test_entity_recall_fenced_by_project(store) -> None:
    mine = _fact(store, "依赖 grpc", anchors=("gRPC",), project_id="p1")
    _fact(store, "依赖 grpc", anchors=("gRPC",), project_id="p2", subject="other")
    indexer = Indexer(store)
    indexer.index_many(
        [store.get(row["id"]) for row in store.db.connection.execute("SELECT id FROM facts")]
    )
    assert [hit[0] for hit in indexer.search_entities(["gRPC"], project_id="p1")] == [
        mine.fact_id
    ]


# ------------------------------------------------------------------ vector index


class _DeterministicEmbedder:
    """Tiny bag-of-chars embedder: deterministic, dependency-free, and good enough to
    prove the plumbing (dimension check, project filter, delete) works."""

    dim = 8

    def __call__(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * self.dim
            for char in text:
                vector[ord(char) % self.dim] += 1.0
            norm = sum(v * v for v in vector) ** 0.5 or 1.0
            vectors.append([v / norm for v in vector])
        return vectors


def test_vector_index_returns_similar_fact(store) -> None:
    embedder = _DeterministicEmbedder()
    indexer = Indexer(store, embedder=embedder)
    fused = _fact(store, "调度器改用 grpc 传输")
    _fact(store, "完全不同的一件事情", subject="other")
    indexer.index_many(
        [store.get(row["id"]) for row in store.db.connection.execute("SELECT id FROM facts")]
    )

    hits = indexer.search_vector(embedder(["调度器改用 grpc 传输"])[0])
    assert hits[0][0] == fused.fact_id


def test_vector_search_respects_project_fence(store) -> None:
    """KNN then post-filter would under-fill; the filter must be inside the KNN query."""
    embedder = _DeterministicEmbedder()
    indexer = Indexer(store, embedder=embedder)
    mine = _fact(store, "调度器改用 grpc 传输", project_id="p1")
    _fact(store, "调度器改用 grpc 传输", project_id="p2", subject="other")
    indexer.index_many(
        [store.get(row["id"]) for row in store.db.connection.execute("SELECT id FROM facts")]
    )

    hits = indexer.search_vector(embedder(["调度器改用 grpc"])[0], project_id="p1")
    assert [hit[0] for hit in hits] == [mine.fact_id]


def test_vector_table_is_created_with_injected_dimension(store) -> None:
    indexer = Indexer(store, embedder=_DeterministicEmbedder())
    assert indexer.ensure_vector_table() is True
    assert indexer._dim == _DeterministicEmbedder.dim


def test_no_embedder_degrades_to_fts_and_entity(store) -> None:
    indexer = Indexer(store)
    assert indexer.ensure_vector_table() is False
    assert indexer.search_vector([0.0] * 4) == []


def test_dimension_mismatch_is_reported_not_stored(store) -> None:
    indexer = Indexer(store, embedder=_DeterministicEmbedder())
    indexer.ensure_vector_table()
    fact = _fact(store, "调度器改用 grpc 传输")
    indexer.index_fact(fact)

    class _Wrong(_DeterministicEmbedder):
        dim = 3

        def __call__(self, texts):
            return [[0.0, 0.0, 1.0] for _ in texts]

    bad = Indexer(store, embedder=_Wrong(), embedding_dim=indexer._dim)
    bad._vec_ready = True
    bad._dim = indexer._dim
    assert bad._index_vector(fact) is False


# ------------------------------------------------------------------------ repair


def test_repair_indexes_facts_written_without_the_indexer(store) -> None:
    """A fact can exist while its index entry does not — that must be repairable."""
    fact = _fact(store, "插件计划周四上线")
    indexer = Indexer(store)
    assert indexer.pending() == [fact.fact_id]

    result = indexer.repair()
    assert result == {"rebuilt": 1, "failures": 0}
    assert indexer.pending() == []
    assert indexer.search_fts(to_fts_query("插件"))[0][0] == fact.fact_id


def test_repair_is_idempotent(store) -> None:
    _fact(store, "插件计划周四上线")
    indexer = Indexer(store)
    indexer.repair()
    assert indexer.repair() == {"rebuilt": 0, "failures": 0}


def test_repair_records_an_audit_row(store) -> None:
    _fact(store, "插件计划周四上线")
    Indexer(store).repair()
    row = store.db.connection.execute(
        "SELECT kind, fact_count, result FROM index_rebuilds"
    ).fetchone()
    assert (row["kind"], row["fact_count"], row["result"]) == ("full", 1, "ok")


def test_remove_fact_clears_every_index(store) -> None:
    embedder = _DeterministicEmbedder()
    indexer = Indexer(store, embedder=embedder)
    fact = _fact(store, "插件计划周四上线", anchors=("插件",))
    indexer.index_fact(fact)

    indexer.remove_fact(fact.fact_id)
    assert indexer.search_fts(to_fts_query("插件")) == []
    assert indexer.search_entities(["插件"]) == []
    assert indexer.search_vector(embedder(["插件"])[0]) == []


# ------------------------------------------------------------------ state filter


def test_is_retrievable_state_excludes_expired() -> None:
    fact = _fact.__wrapped__ if hasattr(_fact, "__wrapped__") else None  # pragma: no cover
    del fact
    from ams.models.fact import Fact, Lifecycle, Validity, Visibility

    expired = Fact(
        fact_id="f1",
        statement="旧计划",
        fact_type=FactType.PLAN,
        project_id="p1",
        attributed_to=AttributedTo.USER,
        sources=(),
        validity=Validity.VALID,
        lifecycle=Lifecycle.ACTIVE,
        visibility=Visibility.NORMAL,
        valid_to="2026-01-01",
    )
    assert is_retrievable_state(expired, "2025-12-31T00:00:00Z") is True
    assert is_retrievable_state(expired, "2026-06-01T00:00:00Z") is False