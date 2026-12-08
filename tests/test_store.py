"""Fact store tests: dedup merge, contradiction detection, provenance integrity.

These cover the write path's three guarantees. Each test names the design rule it
pins, because the rules are the reason the code looks the way it does.
"""

from __future__ import annotations

import pytest

from ams.errors import ProvenanceError
from ams.models.fact import AttributedTo, FactSource, FactType
from ams.store import FactStore, build_fact, record_edge, supersede_fact
from ams.storage.db import open_database

BLOCK = FactSource(file_path="s.md", block_id="s1-t1-b0", block_hash="h1", char_start=0, char_end=8)
BLOCK2 = FactSource(file_path="s.md", block_id="s1-t2-b0", block_hash="h2", char_start=0, char_end=8)


@pytest.fixture
def store() -> FactStore:
    db = open_database(":memory:")
    db.migrate()
    return FactStore(db)


def make(store: FactStore, **overrides: object):
    payload: dict[str, object] = {
        "statement": "插件周四上线",
        "sources": [BLOCK],
        "project_id": "p",
        "fact_type": FactType.PLAN,
        "attributed_to": AttributedTo.USER,
        "subject": "插件",
        "predicate": "上线",
        "object_": "周四",
        "valid_from": "2026-12-08T10:00:00Z",
    }
    payload.update(overrides)
    return build_fact(**payload)  # type: ignore[arg-type]


# ------------------------------------------------------------------ provenance


def test_fact_without_sources_is_rejected(store: FactStore) -> None:
    fact = build_fact(statement="无证据", sources=[], project_id="p")
    with pytest.raises(ProvenanceError):
        store.add(fact)


def test_stored_fact_is_active_and_has_sources(store: FactStore) -> None:
    result = store.add(make(store))
    assert result.status == "inserted"
    assert result.fact.lifecycle == "active"
    assert store.get(result.fact.fact_id) is not None
    assert len(store.sources(result.fact.fact_id)) == 1


# ------------------------------------------------------------------------ dedup


def test_same_slot_same_day_merges_evidence(store: FactStore) -> None:
    """Two sessions saying the same thing are one fact with two citations."""
    first = store.add(make(store))
    second = store.add(make(store, sources=[BLOCK2], valid_from="2026-12-08T23:00:00Z"))
    assert second.status == "merged"
    assert second.fact.fact_id == first.fact.fact_id
    assert len(store.sources(first.fact.fact_id)) == 2
    assert store.count() == 1


def test_identical_evidence_is_a_duplicate_not_a_merge(store: FactStore) -> None:
    store.add(make(store))
    again = store.add(make(store))
    assert again.status == "duplicate"
    assert len(store.sources(again.fact.fact_id)) == 1


def test_merge_keeps_the_existing_statement(store: FactStore) -> None:
    """Rewriting a statement would change what an already-cited fact says."""
    first = store.add(make(store))
    store.add(make(store, statement="插件会在周四上线", sources=[BLOCK2]))
    assert store.get(first.fact.fact_id).statement == "插件周四上线"


def test_merge_raises_confidence_but_never_lowers_it(store: FactStore) -> None:
    first = store.add(make(store, confidence=0.8))
    store.add(make(store, sources=[BLOCK2], confidence=0.4))
    assert store.get(first.fact.fact_id).confidence == pytest.approx(0.8)
    store.add(make(store, sources=[BLOCK2], confidence=0.95))
    assert store.get(first.fact.fact_id).confidence == pytest.approx(0.95)


def test_agent_inference_never_merges_into_user_assertion(store: FactStore) -> None:
    """attributed_to is part of the dedup key (G6)."""
    user = store.add(make(store, attributed_to=AttributedTo.USER))
    agent = store.add(make(store, attributed_to=AttributedTo.AGENT))
    assert agent.status == "inserted"
    assert agent.fact.fact_id != user.fact.fact_id
    assert store.count() == 2


def test_different_projects_are_different_facts(store: FactStore) -> None:
    store.add(make(store, project_id="p1"))
    other = store.add(make(store, project_id="p2"))
    assert other.status == "inserted"
    assert store.count() == 2


def test_different_day_is_a_new_fact(store: FactStore) -> None:
    """The key is day-granular, so a different day is a different assertion slot."""
    store.add(make(store, valid_from="2026-12-08T10:00:00Z"))
    later = store.add(make(store, valid_from="2026-12-09T10:00:00Z"))
    assert later.status == "inserted"


def test_slotless_facts_do_not_all_collide(store: FactStore) -> None:
    """Regression: slotless facts hash their empty slots, so they must not share one key.

    An earlier version keyed purely on the fingerprint, which made every slotless fact
    on the same day collide and raised DuplicateFactError instead of merging.
    """
    a = store.add(make(store, statement="神经质的零散一句", subject="", predicate="", object_=""))
    b = store.add(make(store, statement="另一句毫不相关的话", subject="", predicate="", object_=""))
    assert a.status == "inserted"
    assert b.status == "inserted"
    assert a.fact.fact_id != b.fact.fact_id
    assert store.count() == 2


def test_repeated_slotless_sentence_still_merges(store: FactStore) -> None:
    kwargs = {"subject": "", "predicate": "", "object_": ""}
    first = store.add(make(store, **kwargs))
    again = store.add(make(store, sources=[BLOCK2], **kwargs))
    assert again.status in {"merged", "duplicate"}
    assert again.fact.fact_id == first.fact.fact_id


def test_lookup_and_unique_index_agree() -> None:
    """Every insert must either merge with an existing row or succeed — never collide."""
    db = open_database(":memory:")
    db.migrate()
    store = FactStore(db)
    subjects = ["甲", "乙", ""]
    objects = ["一", "二", ""]
    for day in ("2026-12-08", "2026-12-09"):
        for subject in subjects:
            for object_ in objects:
                for attribution in (AttributedTo.USER, AttributedTo.AGENT):
                    store.add(
                        make(
                            store,
                            statement=f"{subject}关于{object_}的陈述",
                            subject=subject,
                            object_=object_,
                            attributed_to=attribution,
                            valid_from=f"{day}T00:00:00Z",
                        )
                    )
    assert store.count() == 2 * 3 * 3 * 2
    db.close()


# -------------------------------------------------------------- contradictions


def test_different_object_same_slot_is_a_contradiction(store: FactStore) -> None:
    """'周四上线' vs '周五上线' is a conflict, not a duplicate (G6)."""
    store.add(make(store))
    clash = store.add(make(store, statement="插件周五上线", object_="周五"))
    assert clash.status == "collided_contradiction"
    assert store.count() == 2
    rows = store.db.connection.execute(
        "SELECT etype, resolution FROM edges WHERE etype = 'contradicts'"
    ).fetchall()
    assert len(rows) == 1
    assert rows[0]["resolution"] is None, "contradictions must stay unresolved"


def test_contradiction_requires_an_object(store: FactStore) -> None:
    """An empty object is missing information, not a conflicting value."""
    store.add(make(store))
    blank = store.add(make(store, statement="插件上线", object_=""))
    assert blank.status == "inserted"
    assert store.db.connection.execute(
        "SELECT COUNT(*) FROM edges WHERE etype = 'contradicts'"
    ).fetchone()[0] == 0


def test_contradiction_across_attribution_is_not_flagged(store: FactStore) -> None:
    """The user and the agent disagreeing is not a contradiction record."""
    store.add(make(store, attributed_to=AttributedTo.USER))
    other = store.add(make(store, attributed_to=AttributedTo.AGENT, object_="周五"))
    assert other.status == "inserted"
    assert other.contradiction_with == ()


def test_contradiction_edge_cites_the_contradicting_block(store: FactStore) -> None:
    """A contradiction is the one edge type a reader checks by hand, so it must cite.

    It used to be written with ``evidence_ref`` NULL, which made all 30 contradiction
    edges in the synthetic corpus unciteable and made the "dangling edge" metric look
    like a source-change problem when it was really a write-path one.
    """
    store.add(make(store))
    clash = store.add(make(store, statement="插件周五上线", object_="周五", sources=[BLOCK2]))
    assert clash.status == "collided_contradiction"
    row = store.db.connection.execute(
        "SELECT evidence_ref FROM edges WHERE etype = 'contradicts'"
    ).fetchone()
    assert row["evidence_ref"] == "s1-t2-b0"


def test_contradiction_edge_is_not_counted_as_dangling(store: FactStore) -> None:
    from ams.edges import dangling_edges, unreferenced_edges

    store.add(make(store))
    store.add(make(store, statement="插件周五上线", object_="周五", sources=[BLOCK2]))
    assert dangling_edges(store) == []
    assert unreferenced_edges(store) == []


# -------------------------------------------------------------- block lookups


def test_by_block_returns_every_fact_citing_it(store: FactStore) -> None:
    """In-place edits invalidate exactly this set (G5)."""
    store.add(make(store))
    store.add(make(store, object_="周五", statement="插件周五上线"))
    ids = {fact.fact_id for fact in store.by_block("s1-t1-b0")}
    assert len(ids) == 2
    assert store.by_block("no-such-block") == []


# --------------------------------------------------------------- supersession


def test_supersede_marks_old_and_adds_edge(store: FactStore) -> None:
    old = store.add(make(store))
    new = store.add(make(store, object_="周五", valid_from="2026-12-09T10:00:00Z"))
    supersede_fact(store, old.fact.fact_id, new.fact.fact_id)
    assert store.get(old.fact.fact_id).validity == "superseded"
    row = store.db.connection.execute(
        "SELECT src_fact, dst_fact FROM edges WHERE etype = 'supersedes'"
    ).fetchone()
    assert (row["src_fact"], row["dst_fact"]) == (new.fact.fact_id, old.fact.fact_id)


def test_supersede_unknown_fact_is_rejected(store: FactStore) -> None:
    old = store.add(make(store))
    with pytest.raises(ProvenanceError):
        supersede_fact(store, old.fact.fact_id, "f_missing")


def test_supersede_edge_cites_the_replacing_block(store: FactStore) -> None:
    old = store.add(make(store))
    new = store.add(
        make(store, object_="周五", sources=[BLOCK2], valid_from="2026-12-09T10:00:00Z")
    )
    supersede_fact(store, old.fact.fact_id, new.fact.fact_id)
    row = store.db.connection.execute(
        "SELECT evidence_ref FROM edges WHERE etype = 'supersedes'"
    ).fetchone()
    assert row["evidence_ref"] == "s1-t2-b0"


def test_record_edge_is_idempotent(store: FactStore) -> None:
    a = store.add(make(store))
    b = store.add(make(store, object_="周五", valid_from="2026-12-09T10:00:00Z"))
    record_edge(store, src_fact=a.fact.fact_id, dst_fact=b.fact.fact_id, etype="refines")
    record_edge(store, src_fact=a.fact.fact_id, dst_fact=b.fact.fact_id, etype="refines")
    count = store.db.connection.execute(
        "SELECT COUNT(*) FROM edges WHERE etype = 'refines'"
    ).fetchone()[0]
    assert count == 1