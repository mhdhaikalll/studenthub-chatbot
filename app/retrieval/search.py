"""Merge metadata hits and vector hits into one ranked list (spec 7.5).

Reciprocal rank fusion (k=60): `score = sum 1 / (60 + rank_i)`. It needs no
training data and no tuning, which is why v1 uses it instead of a learned
ranker. A rerank hook exists but is a no-op until P6 turns it on.

Degradation rule (AGENTS.md 2.10): if the vector store is unavailable, return
metadata-only results and set `vector_degraded`, so the prompt can say the search
was partial instead of silently pretending it was complete.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Final

from app.retrieval.types import ChunkHit

RRF_K: Final = 60
FINAL_TOP: Final = 6


@dataclass(frozen=True, slots=True)
class Hit:
    kind: str  # "resource" | "discussion" | "chunk"
    id: str
    title: str
    text: str
    url: str
    course_code: str | None = None
    truncated: bool = False
    score: float = 0.0


@dataclass
class SearchOutcome:
    hits: list[Hit] = field(default_factory=list)
    vector_degraded: bool = False


def rrf(ranked_lists: list[list[str]], *, k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, key in enumerate(ranked):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return scores


def fuse(
    metadata: list[Hit],
    chunks: list[ChunkHit],
    *,
    resources: dict[str, Hit] | None = None,
    top: int = FINAL_TOP,
) -> list[Hit]:
    """Fuse by document id so one resource does not fill the whole result set."""
    by_key: dict[str, Hit] = {}
    resource_meta = resources or {}

    # Both lists key resources the same way, so the same document cannot appear
    # twice when metadata search and vector search both return it.
    meta_ids = [f"resource:{hit.id}" for hit in metadata]
    for hit in metadata:
        by_key[f"resource:{hit.id}"] = hit

    chunk_ids: list[str] = []
    best_chunk: dict[str, ChunkHit] = {}
    for chunk in chunks:
        key = f"resource:{chunk.resource_id}"
        chunk_ids.append(key)
        current = best_chunk.get(key)
        if current is None or chunk.distance < current.distance:
            best_chunk[key] = chunk

    for key, chunk in best_chunk.items():
        resource_id = chunk.resource_id
        base = resource_meta.get(resource_id)
        if base is not None:
            by_key[key] = Hit(
                kind="resource",
                id=resource_id,
                title=base.title,
                text=chunk.text,
                url=base.url,
                course_code=base.course_code or chunk.course_code,
            )
        else:
            by_key[key] = Hit(
                kind="resource",
                id=resource_id,
                title=_first_line(chunk.text),
                text=chunk.text,
                url=f"/resources/{resource_id}",
                course_code=chunk.course_code,
            )

    scores = rrf([meta_ids, chunk_ids])
    ranked = sorted(
        by_key.values(),
        key=lambda hit: scores.get(_key_of(hit), 0.0),
        reverse=True,
    )
    return [
        Hit(
            kind=hit.kind,
            id=hit.id,
            title=hit.title,
            text=hit.text,
            url=hit.url,
            course_code=hit.course_code,
            truncated=hit.truncated,
            score=scores.get(_key_of(hit), 0.0),
        )
        for hit in ranked[:top]
    ]


def _key_of(hit: Hit) -> str:
    return f"resource:{hit.id}" if hit.kind == "resource" else hit.id


def _first_line(text: str) -> str:
    return text.splitlines()[0][:120] if text else "Untitled"


RerankFn = Callable[[str, list[Hit]], Awaitable[list[Hit]]]


async def search(
    *,
    query_text: str,
    metadata: Callable[[], Awaitable[list[Hit]]],
    vector: Callable[[], Awaitable[list[ChunkHit]]],
    resources: dict[str, Hit] | None = None,
    rerank: RerankFn | None = None,
    top: int = FINAL_TOP,
) -> SearchOutcome:
    """Metadata + vector retrieval with a tested degradation path."""
    meta_hits = await metadata()
    try:
        chunk_hits = await vector()
    except Exception:  # vector store down: metadata-only, and say so
        return SearchOutcome(hits=meta_hits[:top], vector_degraded=True)

    hits = fuse(meta_hits, chunk_hits, resources=resources, top=top)
    if rerank is not None and hits:
        hits = await rerank(query_text, hits)
    return SearchOutcome(hits=hits, vector_degraded=False)


def any_hit_raw(hit: Hit) -> dict[str, Any]:
    """Prompt-shaped view of a hit (spec 7.6). `truncated` is surfaced, not hidden."""
    payload: dict[str, Any] = {
        "kind": hit.kind,
        "id": hit.id,
        "title": hit.title,
        "url": hit.url,
        "text": hit.text,
    }
    if hit.course_code:
        payload["courseCode"] = hit.course_code
    if hit.truncated:
        payload["truncated"] = True
    return payload
