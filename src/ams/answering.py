"""The one function a caller should use: search, pack, log.

Retrieval, packing and logging are three separate decisions, and every caller that composes
them by hand re-decides all three. That is how two callers end up with different answers for
the same question: one passes ``depth=1`` and the other does not, one logs and the other does
not, and afterwards nobody can tell which of the recorded queries are comparable.

``answer`` is not a convenience wrapper — it is the definition of "what the system does when
asked". It is deliberately small, and it exists so that the CLI, the bench harnesses and the
plugin entry point all describe the same pipeline:

    search(project fence) -> pack(token and node budgets) -> log(one row)

**Logging is opt-in per call, not global.** A bench harness that runs two retrievals to
compare them must not double-log, and a test must be able to see an empty log. ``log=True``
is the default because the ordinary caller is the one whose queries are worth counting.

**The answer carries its own coverage statement.** ``Answer.coverage_line`` is what a caller
shows instead of nothing when the context came back short: "no memory" and "memory withheld"
demand different behaviour from the caller, and the packer already knows which one happened.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ams import pack as packing
from ams import qlog
from ams.retrieve import RetrievalBudget, RetrievalResult, Retriever
from ams.store import FactStore

# ``pack`` is imported as a *module attribute lookup* rather than as a name, and that is not
# a style choice. ``from ams import pack as packing`` shadows nothing today and shadowing is
# exactly the problem: this module defines ``answer()`` while ``ams.pack`` defines ``pack()``,
# and a parameter named for either turns the module import into an UnboundLocalError on the
# first call — which fails as "no results", not as an error, because the empty result path
# runs before the module is touched.
from ams import pack


@dataclass(slots=True)
class Answer:
    """A retrieval plus the context built from it, and the log row they produced."""

    result: RetrievalResult
    context: pack.PackedContext
    logged: int | None = None

    @property
    def facts(self) -> tuple[str, ...]:
        return self.context.fact_ids

    @property
    def text(self) -> str:
        """The packed context as rendered, including the coverage footer."""
        return self.context.render()

    @property
    def coverage_line(self) -> str:
        return self.context.coverage_line()

    def as_dict(self) -> dict[str, object]:
        return {
            "query": self.result.query,
            "facts": list(self.facts),
            "tokens": self.context.tokens,
            "context": self.text,
            "coverage": self.context.coverage,
            "coverage_line": self.coverage_line,
            "contradictions": [pair.as_dict() for pair in self.result.contradictions],
            "tombstones": list(self.result.tombstones),
            "degraded": list(self.result.degraded),
            "elapsed_ms": round(self.result.elapsed_ms, 4),
            "logged": self.logged,
        }


def answer(
    store: FactStore,
    query: str,
    project_id: str | None,
    *,
    retriever: Retriever | None = None,
    limit: int = 10,
    depth: int = 0,
    budget: RetrievalBudget | None = None,
    cross_project: bool = False,
    include_superseded: bool = False,
    source_text: dict[str, tuple[int, str]] | dict[str, str] | None = None,
    log: bool = True,
    now: str | None = None,
) -> Answer:
    """Answer one question: retrieve, pack under both budgets, record.

    ``budget`` supplies the token and node ceilings. Passing none uses the design defaults
    from ``RetrievalBudget`` — not from ``pack``, so the two stages cannot drift apart:
    one budget object governs the whole answer.
    """
    budget = budget or RetrievalBudget()
    if retriever is None:
        # The indexer is built here, and only here. Passing none left the vector, entity and
        # lexical paths unregistered — and the symptom was not an error: the slot path still
        # answered with fewer, worse facts, so "I forgot to index" looked exactly like "the
        # memory does not have much to say". ``repair()`` is idempotent, so indexing on the
        # answer path costs one indexed-facts query on a warm store.
        from ams.embedding import load_embedder
        from ams.index import Indexer

        # ``load_embedder`` returns ``None`` when the vendored snapshot is absent, which
        # is the supported degraded mode: the vector path stops voting and the other
        # three still answer. Wiring it here rather than at each entry point is what
        # keeps the CLI, the MCP server and the plugin on the same configuration.
        indexer = Indexer(store, embedder=load_embedder())
        indexer.repair()
        retriever = Retriever(store, indexer, budget=budget)
    result = retriever.search(
        query,
        project_id,
        limit=limit if limit > 0 else budget.nodes,
        depth=depth,
        now=now,
        cross_project=cross_project,
        include_superseded=include_superseded,
        measure_fence=True,
    )
    context = pack.pack(
        store,
        result,
        source_text=source_text,
        token_budget=budget.tokens,
        node_budget=budget.nodes,
    )
    logged = (
        qlog.record(store, result, depth=depth, cross_project=cross_project, packed=context, at=now)
        if log
        else None
    )
    return Answer(result=result, context=context, logged=logged)


__all__ = ["Answer", "answer"]