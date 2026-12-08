"""Text normalisation and tokenisation for retrieval.

Verified on SQLite 3.50.4 / FTS5: the ``unicode61`` tokeniser treats a run of CJK as a
*single* token, so ``MATCH '插件'`` against ``插件计划周四上线`` returns nothing. Chinese
retrieval is therefore broken out of the box, and no amount of query rewriting fixes it —
the index itself has to hold segmentable tokens.

Chosen approach: **CJK bigrams**. ``插件计划`` becomes ``插件 件计 计划``. This is what
``unicode61`` does well (space-delimited ASCII-ish tokens) and it keeps adjacency
information that plain per-character segmentation throws away. The cost is index size —
roughly 2x tokens for CJK text — which is acceptable at the scale this system targets
and is the honest trade for not shipping a dictionary-based segmenter.

Latin text is lowercased and split on non-word boundaries, so ``PostgreSQL`` and
``postgres`` match on the query side after the same normalisation. No stemming: the
corpus is bilingual technical prose, and a stemmer that mangles ``gRPC`` or ``v0.1.9``
costs more precision than it buys recall.
"""

from __future__ import annotations

import re
import unicodedata

_CJK_RANGES = (
    (0x3400, 0x4DBF),  # CJK Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xF900, 0xFAFF),  # Compatibility Ideographs
    (0x3040, 0x30FF),  # Hiragana / Katakana
    (0xAC00, 0xD7AF),  # Hangul syllables
)
_WORD = re.compile(r"[0-9a-z]+(?:[.\-_][0-9a-z]+)*")
# Symbols that carry meaning in technical prose and would otherwise be dropped.
_SYMBOLS = frozenset({"+", "#"})


def is_cjk(char: str) -> bool:
    code = ord(char)
    return any(low <= code <= high for low, high in _CJK_RANGES)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def cjk_bigrams(run: str) -> list[str]:
    """Split a run of CJK characters into overlapping bigrams.

    A single-character run is emitted as itself: a lone character is still a legitimate
    query target, and dropping it would make one-character searches return nothing.
    """
    chars = [char for char in run if is_cjk(char)]
    if len(chars) <= 1:
        return ["".join(chars)] if chars else []
    return ["".join(chars[i : i + 2]) for i in range(len(chars) - 1)]


def tokenize(text: str) -> list[str]:
    """Produce the token stream stored in the FTS index and used for queries.

    Tokens are ordered as they appear so that ``bm25`` sees a sensible document, and
    duplicates are kept: term frequency is a real ranking signal and deduplicating would
    destroy it.
    """
    if not text:
        return []

    folded = _fold(text)
    tokens: list[str] = []

    # One pass over the folded text, alternating between CJK runs and everything else.
    # A single pass keeps token order faithful to the document; two independent scans
    # would interleave the alphabets wrongly.
    position = 0
    length = len(folded)
    while position < length:
        char = folded[position]
        if is_cjk(char):
            end = position
            while end < length and is_cjk(folded[end]):
                end += 1
            tokens.extend(cjk_bigrams(folded[position:end]))
            position = end
            continue
        match = _WORD.match(folded, position)
        if match:
            tokens.append(match.group(0))
            position = match.end()
            continue
        if char in _SYMBOLS:
            tokens.append(char)
        position += 1

    return [token for token in tokens if token]


def query_tokens(text: str) -> list[str]:
    """Tokens for a query, deduplicated.

    Query-side repeats carry no signal and inflate the OR clause, so they are removed
    here even though the document side keeps them.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for token in tokenize(text):
        if token in seen:
            continue
        seen.add(token)
        ordered.append(token)
    return ordered


def to_fts_query(text: str) -> str:
    """Build an FTS5 MATCH expression from free text.

    Every token is quoted and OR-ed. Quoting is mandatory: tokens like ``v0.1.9`` or
    ``c++`` otherwise parse as FTS5 syntax and raise ``fts5: syntax error``. OR rather
    than implicit AND, because a query that is partly out of vocabulary should still
    retrieve — the ranker decides, not the parser.
    """
    tokens = query_tokens(text)
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"' for token in tokens)