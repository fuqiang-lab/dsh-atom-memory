"""L5's last stage: turn a retrieval result into what a caller can actually read.

Retrieval ends with a ranked list of facts; a caller needs text, citations, a budget and a
statement of what it is *not* seeing. The gap between the two is where most memory systems
quietly become unsafe, because it is the stage that decides *what the model is allowed to
see* — and it is usually a ``"\\n".join`` in a prompt builder, which means none of the
invariants hold there.

Four properties this packer enforces:

**Budget is a hard stop, not a preference.** §10 fixes a token budget and a node budget and
says truncation beats a timeout. Both are counted here, and what was dropped is reported,
because a silently truncated context is a reader who believes they saw everything.

**Every item carries its citation.** A fact without resolvable evidence has no business in a
context: the reader cannot check it and the caller cannot show it. ``ams.evidence.resolve``
decides that, so the packing path and the answer path cannot disagree about what is quotable.

**Deletions and disagreements travel with the answer.** A tombstone is rendered as a notice
(id + "here there was content, deleted"), never as text, and unresolved contradictions are
attached as co-presented statements. Both are attached *after* the budget is spent on real
facts: a notice is small and must not be crowded out by the content it warns about.

**The context says what it omitted.** §5's 覆盖度声明 is built from what retrieval *recorded*
(``RetrievalResult.dropped`` and ``filters``), never re-derived here. The distinction that
matters: "there is no memory about this" and "there is memory and it was filtered, expired or
cut" are the same three empty lines to a reader, and only the second is actionable. A footer
is emitted only when something was in fact withheld — a declaration that always says "nothing
was omitted" trains readers to ignore the one that matters.

Deliberately not here: prose synthesis. Filling slots and writing sentences is the side
LLM's job at query time (§7), and doing it here would put generated text inside the layer
that is supposed to be evidence-only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from ams.evidence import Evidence, EvidenceState, render_citation, resolve
from ams.models.fact import AttributedTo, Fact
from ams.retrieve import Contradiction, RetrievalResult
from ams.store import FactStore
from ams.blocks import estimate_tokens

# §10's budgets. The token budget is the one the model pays for; the node budget is the one
# the reader pays for, and it is smaller because twenty facts is already more than a person
# reads in one screen.
DEFAULT_TOKEN_BUDGET = 2000
DEFAULT_NODE_BUDGET = 50
# What a notice costs. Charged, not free: notices are part of the context a model sees.
NOTICE_TOKENS = 24


class PackedState:
    """Why an item is in the context, so a consumer can style it without re-deriving it."""

    FACT = "fact"
    TOMBSTONE = "tombstone"
    CONTRADICTION = "contradiction"


@dataclass(frozen=True, slots=True)
class PackedItem:
    """One line of context: a citation plus what it is."""

    state: str
    citation: str
    fact_id: str = ""
    tokens: int = 0
    quote: str = ""
    expanded_from: str | None = None


@dataclass
class PackedContext:
    query: str
    items: list[PackedItem] = field(default_factory=list)
    tokens: int = 0
    dropped_facts: int = 0
    dropped_for: str = ""
    degraded: tuple[str, ...] = ()
    #: §5's coverage statement, from what retrieval recorded rather than re-derived here.
    coverage: dict[str, object] = field(default_factory=dict)
    #: Reasons this packer itself withheld something that reached it.
    withheld: dict[str, int] = field(default_factory=dict)

    @property
    def fact_ids(self) -> tuple[str, ...]:
        return tuple(item.fact_id for item in self.items if item.state == PackedState.FACT)

    def render(self) -> str:
        """The context as text, with the coverage footer when there is one."""
        body = "\n".join(item.citation for item in self.items)
        footer = self.coverage_line()
        if not footer:
            return body
        return f"{body}\n\n{footer}" if body else footer

    def coverage_line(self) -> str:
        """One line naming what the answer does *not* contain, or ``""``.

        Empty when nothing was withheld, on purpose: a declaration that is always present
        and almost always says "nothing was omitted" teaches the reader to skip the one
        that says otherwise.
        """
        withheld = dict(self.coverage.get("dropped") or {})  # type: ignore[arg-type]
        for reason, count in self.withheld.items():
            withheld[reason] = withheld.get(reason, 0) + count
        parts: list[str] = []
        labels = {
            "budget": "预算截断",
            "expired": "已过期",
            "superseded": "已被取代",
            "not_visible": "受限或已删除",
            "invalidated": "待人工复核",
            "retired": "已退役",
            "missing": "已不存在",
            "invalid": "无有效引文",
            "tombstones": "已删除通知未容纳",
            "contradictions": "矛盾提示未容纳",
        }
        for reason in sorted(withheld):
            count = int(withheld[reason])
            if count:
                parts.append(f"{labels.get(reason, reason)} {count}")
        if self.dropped_facts and "预算截断" not in " ".join(parts):
            parts.append(f"预算截断 {self.dropped_facts}")
        if not parts:
            return ""
        scope = self.coverage.get("scope") or ""
        prefix = f"[覆盖度] 仅列出 {len(self.fact_ids)} 条"
        if scope:
            prefix += f"（{scope}）"
        return prefix + "；未列出：" + "、".join(parts) + "。这是过滤与预算的结果，不代表没有更多记录。"

    def as_dict(self) -> dict[str, object]:
        return {
            "query": self.query,
            "tokens": self.tokens,
            "items": len(self.items),
            "facts": len(self.fact_ids),
            "dropped_facts": self.dropped_facts,
            "dropped_for": self.dropped_for,
            "states": sorted({item.state for item in self.items}),
            "coverage": self.coverage,
            "withheld": dict(self.withheld),
            "coverage_line": self.coverage_line(),
        }


def pack(
    store: FactStore,
    result: RetrievalResult,
    *,
    source_text: dict[str, tuple[int, str]] | dict[str, str] | None = None,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    node_budget: int = DEFAULT_NODE_BUDGET,
) -> PackedContext:
    """Fit a retrieval result into a context under both budgets.

    **Notices get a reserved slice, and that is the whole trick.** Two things must survive a
    tight budget — a deletion notice and a disagreement — because an answer that omitted its
    caveat is worse than a shorter answer. Appending them after the facts had already spent
    the budget made ``tokens`` exceed the hard stop, which is a worse bug than the one it was
    trying to avoid: a budget that can be overrun is not a budget. So a slice is taken off the
    top for the notices that are known to exist, and they spend from the full budget.
    """
    context = PackedContext(query=result.query, degraded=result.degraded)
    # Copy, not reference: the caller's result is a value, and a context that mutates the
    # record it was built from is a debugging trap the moment two contexts exist for one
    # query (which is exactly what the budget ladder does).
    context.coverage = dict(result.coverage() if hasattr(result, "coverage") else {})
    if result.filters is not None:
        context.coverage["scope"] = result.filters.project_id or "全部项目"
    if token_budget <= 0 or node_budget <= 0:
        context.dropped_for = "budget"
        context.dropped_facts = len(result.hits)
        return context

    notices = len(result.contradictions) + len(result.tombstones)
    # Half the budget at most: a resize that starves the content makes the caveat useless
    # (it warns about facts the reader cannot see), so both halves have to fit something.
    reserve = min(NOTICE_TOKENS * notices, token_budget // 2)
    facts_budget = token_budget - reserve

    remaining = len(result.hits)
    for hit in result.hits:
        remaining -= 1
        if hit.fact is None:
            continue
        evidence = resolve(store, hit.fact_id, source_text=source_text)
        if evidence.state is EvidenceState.DELETED:
            # Existence stays visible even at the top of the list; §6 requires expansion to
            # stop at a tombstone and say so rather than silently skip it.
            if _attach_notice(context, PackedState.TOMBSTONE, render_citation(evidence), hit.fact_id, token_budget, node_budget):
                continue
            context.dropped_for = context.dropped_for or "budget"
            context.withheld["budget"] = context.withheld.get("budget", 0) + 1
            continue
        if not evidence.quotable:
            # Restricted, gone or changed: the reader gets the reason, not the content.
            if _attach_notice(context, PackedState.TOMBSTONE, render_citation(evidence), hit.fact_id, token_budget, node_budget):
                continue
            context.dropped_for = context.dropped_for or "budget"
            context.withheld["not_visible"] = context.withheld.get("not_visible", 0) + 1
            continue

        cost = _cost(hit.fact, evidence)
        if not _fits(context, cost, len(context.items), node_budget, facts_budget):
            context.dropped_for = "tokens"
            context.dropped_facts = remaining + 1
            context.withheld["budget"] = context.withheld.get("budget", 0) + remaining + 1
            break
        context.items.append(
            PackedItem(
                state=PackedState.FACT,
                citation=_render(hit.fact, evidence),
                fact_id=hit.fact_id,
                tokens=cost,
                quote=evidence.quote,
                expanded_from=hit.expanded_from,
            )
        )
        context.tokens += cost

    _attach_tombstones(context, result.tombstones, token_budget, node_budget)
    _attach_contradictions(context, result.contradictions, token_budget, node_budget)
    return context


def _attach_notice(
    context: PackedContext,
    state: str,
    citation: str,
    fact_id: str,
    token_budget: int,
    node_budget: int,
) -> bool:
    """Add one notice if it fits the *full* budget. Returns whether it was added."""
    if not _fits(context, NOTICE_TOKENS, len(context.items), node_budget, token_budget):
        return False
    context.items.append(
        PackedItem(state=state, citation=citation, fact_id=fact_id, tokens=NOTICE_TOKENS)
    )
    context.tokens += NOTICE_TOKENS
    return True


def _attach_tombstones(
    context: PackedContext,
    fact_ids: Sequence[str],
    token_budget: int,
    node_budget: int,
) -> None:
    """Tombstones the retriever found but that never became hits.

    A tombstoned fact is filtered out of the ranked list by ``_prune`` — it must not be
    served — so the only way it reaches the reader is this notice. Without it a deleted
    memory would be indistinguishable from a memory that never existed, which is the exact
    failure the tombstone axis exists to prevent.
    """
    already = {item.fact_id for item in context.items}
    dropped = 0
    for fact_id in fact_ids:
        if fact_id in already:
            continue
        if not _attach_notice(
            context,
            PackedState.TOMBSTONE,
            f"[{PackedState.TOMBSTONE}] {fact_id} 此处曾有内容，已删除；审计记录保留",
            fact_id,
            token_budget,
            node_budget,
        ):
            dropped += 1
    if dropped:
        context.dropped_for = context.dropped_for or f"tombstones:{dropped}"
        context.withheld["tombstones"] = dropped


def _attach_contradictions(
    context: PackedContext,
    contradictions: Sequence[Contradiction],
    token_budget: int,
    node_budget: int,
) -> None:
    """Attach disagreements, stating plainly that nothing was decided."""
    dropped = 0
    for pair in contradictions:
        citation = (
            f"[{PackedState.CONTRADICTION}] {pair.fact_id} «{pair.statement}»"
            f" <> {pair.other_id} «{pair.other_statement}»  未裁决，两条并列"
        )
        if not _attach_notice(
            context, PackedState.CONTRADICTION, citation, pair.fact_id, token_budget, node_budget
        ):
            dropped += 1
    if dropped:
        context.dropped_for = context.dropped_for or f"contradictions:{dropped}"
        context.withheld["contradictions"] = dropped


def _render(fact: Fact, evidence: Evidence) -> str:
    """One line: who asserted it, then the citation.

    The attribution is part of the citation because G6 makes it part of the identity: an
    agent's inference must never read as a user's assertion, and a context that omits "who
    said it" hands the reader two sentences that look equally authoritative.
    """
    return f"{render_citation(evidence)} [{attribution_note(fact)}]"


def _cost(fact: Fact, evidence: Evidence) -> int:
    """Tokens a fact costs: its statement plus the citation line.

    The quote is not charged separately because it is a substring of the statement in every
    case this system produces; charging it would make the budget depend on how the extractor
    happened to anchor.
    """
    return estimate_tokens(fact.statement) + estimate_tokens(evidence.block_id) + 4


def _fits(
    context: PackedContext, cost: int, nodes: int, node_budget: int, token_budget: int
) -> bool:
    """Both budgets are hard stops: a fact either fits entirely or it is not included."""
    if nodes >= node_budget:
        return False
    return context.tokens + cost <= token_budget


def attribution_note(fact: Fact) -> str:
    """Who said it, in one word.

    Attributions are not interchangeable: an agent's inference must never read as a user's
    assertion (G6), so the packer labels every fact rather than leaving the reader to guess
    from context.
    """
    return {
        AttributedTo.USER: "用户",
        AttributedTo.AGENT: "Agent 推断",
        AttributedTo.SYSTEM: "系统",
        AttributedTo.EXTERNAL: "外部",
    }[fact.attributed_to]
