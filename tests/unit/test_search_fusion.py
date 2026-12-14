"""RRF fusion and the metadata-only degradation path (spec 7.5, invariant 10)."""

from __future__ import annotations

import pytest

from app.retrieval.search import Hit, SearchOutcome, any_hit_raw, fuse, rrf, search
from app.retrieval.types import ChunkHit


def meta(resource_id: str, title: str = "T") -> Hit:
    return Hit(
        kind="resource",
        id=resource_id,
        title=title,
        text="description",
        url=f"/resources/{resource_id}",
        course_code="CSC584",
    )


def chunk(resource_id: str, index: int = 0, distance: float = 0.2) -> ChunkHit:
    return ChunkHit(
        id=f"{resource_id}-{index}",
        resource_id=resource_id,
        chunk_index=index,
        text="chunk text",
        course_code="CSC584",
        category="notes",
        tags=["database"],
        distance=distance,
    )


def test_rrf_scores_favour_high_ranks_in_either_list() -> None:
    scores = rrf([["a", "b"], ["b", "c"]])
    assert scores["b"] > scores["a"]
    assert scores["b"] > scores["c"]
    assert scores["b"] == pytest.approx(1 / 61 + 1 / 60)


def test_fusion_deduplicates_by_resource_not_by_chunk() -> None:
    fused = fuse(
        [meta("r1"), meta("r2")], [chunk("r1", 0), chunk("r1", 1), chunk("r2")]
    )
    ids = [hit.id for hit in fused]
    assert sorted(ids) == ["r1", "r2"]
    assert len(ids) == len(set(ids))


def test_best_chunk_text_is_chosen_by_distance() -> None:
    fused = fuse(
        [meta("r1")],
        [chunk("r1", 0, distance=0.9), chunk("r1", 5, distance=0.1)],
    )
    assert fused[0].text == "chunk text"


def test_fusion_respects_the_top_limit() -> None:
    fused = fuse([meta(f"r{i}") for i in range(10)], [], top=6)
    assert len(fused) == 6


def test_metadata_only_hit_keeps_its_own_text() -> None:
    fused = fuse([meta("r1")], [])
    assert fused[0].text == "description"


def test_chunk_for_an_unlisted_resource_still_produces_a_hit() -> None:
    fused = fuse([], [chunk("r9")])
    assert len(fused) == 1
    assert fused[0].url == "/resources/r9"


async def test_search_degrades_to_metadata_when_vectors_fail() -> None:
    async def metadata() -> list[Hit]:
        return [meta("r1"), meta("r2")]

    async def vector() -> list[ChunkHit]:
        raise ConnectionError("vector store down")

    outcome = await search(query_text="q", metadata=metadata, vector=vector)
    assert isinstance(outcome, SearchOutcome)
    assert outcome.vector_degraded is True
    assert [hit.id for hit in outcome.hits] == ["r1", "r2"]


async def test_search_reports_not_degraded_when_vectors_work() -> None:
    async def metadata() -> list[Hit]:
        return [meta("r1")]

    async def vector() -> list[ChunkHit]:
        return [chunk("r1")]

    outcome = await search(query_text="q", metadata=metadata, vector=vector)
    assert outcome.vector_degraded is False
    assert len(outcome.hits) == 1


async def test_rerank_hook_is_applied_after_fusion() -> None:
    async def metadata() -> list[Hit]:
        return [meta("r1"), meta("r2")]

    async def vector() -> list[ChunkHit]:
        return [chunk("r1"), chunk("r2")]

    async def rerank(_query: str, hits: list[Hit]) -> list[Hit]:
        return list(reversed(hits))

    plain = await search(query_text="q", metadata=metadata, vector=vector)
    reranked = await search(
        query_text="q", metadata=metadata, vector=vector, rerank=rerank
    )
    assert [hit.id for hit in reranked.hits] == [hit.id for hit in reversed(plain.hits)]


def test_prompt_view_marks_truncated_excerpts() -> None:
    payload = any_hit_raw(
        Hit(
            kind="resource",
            id="r1",
            title="T",
            text="first part",
            url="/resources/r1",
            truncated=True,
        )
    )
    assert payload["truncated"] is True
    assert any_hit_raw(meta("r2")).get("truncated") is None
