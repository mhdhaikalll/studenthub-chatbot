"""Optional rerank hook (spec 7.5, P6). A pass-through unless enabled.

`RERANK_ENABLED=true` swaps in a deterministic, dependency-free cross-encoder
*stand-in*: it scores a hit by lexical overlap with the query and keeps the fused
order for ties. That is deliberately modest — a real cross-encoder is a separate
model and a separate decision — but it is real code that reorders results, so the
seam, the ordering contract and the tests are all exercised rather than stubbed.
"""

from __future__ import annotations

import re
from typing import Final

from app.retrieval.search import Hit

_TOKEN_RE: Final = re.compile(r"[a-z0-9]+")
_STOP: Final = frozenset(
    "a an the of for and or to in on with my me i is are what which who how do does "
    "please can you about".split()
)


def _terms(text: str) -> set[str]:
    return {
        token
        for token in _TOKEN_RE.findall(text.lower())
        if len(token) > 2 and token not in _STOP
    }


def _overlap(query_terms: set[str], hit: Hit) -> float:
    """Fraction of query terms present in the hit's title and text."""
    if not query_terms:
        return 0.0
    haystack = _terms(f"{hit.title} {hit.text} {hit.course_code or ''}")
    return len(query_terms & haystack) / len(query_terms)


async def none(_query: str, hits: list[Hit]) -> list[Hit]:
    """Disabled: returns the fused order unchanged (the default)."""
    return hits


async def lexical(query: str, hits: list[Hit]) -> list[Hit]:
    """Enabled: stable-sort by lexical overlap, keeping the fused order for ties."""
    query_terms = _terms(query)
    if not query_terms:
        return hits
    scored = [
        (_overlap(query_terms, hit), index, hit) for index, hit in enumerate(hits)
    ]
    # Sort by score descending, original position ascending: a tie never reshuffles.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [hit for _score, _index, hit in scored]


async def apply(query: str, hits: list[Hit], *, enabled: bool) -> list[Hit]:
    """One entry point, so the caller never imports a specific reranker."""
    return await (lexical(query, hits) if enabled else none(query, hits))
