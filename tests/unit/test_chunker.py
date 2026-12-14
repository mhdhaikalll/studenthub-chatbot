"""Chunker: boundaries, overlap, header prefix, idempotent ids, empty text."""

from __future__ import annotations

from app.retrieval.chunker import (
    OVERLAP_TOKENS,
    TARGET_TOKENS,
    chunk_id,
    chunk_text,
    content_hash,
    make_header,
)


def build(text: str, **kwargs: object) -> list[object]:
    return chunk_text(
        text,
        resource_id="9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d",
        title="CSC584 Lecture 1",
        course_code="CSC584",
        category="Lecture notes",
        tags=["database", "sql"],
        **kwargs,  # type: ignore[arg-type]
    )


def test_empty_text_produces_no_chunks() -> None:
    assert build("") == []
    assert build("   \n\n  ") == []


def test_short_text_is_one_chunk_with_the_header() -> None:
    chunks = build("Normalisation removes redundancy.")
    assert len(chunks) == 1
    header = make_header(
        title="CSC584 Lecture 1",
        course_code="CSC584",
        category="Lecture notes",
        tags=["database", "sql"],
    )
    assert chunks[0].text.startswith(header)  # type: ignore[attr-defined]
    assert "Normalisation removes redundancy." in chunks[0].text  # type: ignore[attr-defined]


def test_header_shape() -> None:
    header = make_header(
        title="Notes", course_code="CSC584", category="Slides", tags=["a", "b"]
    )
    assert header == "Notes | CSC584 | Slides | tags: a, b"


def test_header_omits_missing_course_and_category() -> None:
    header = make_header(title="Notes", course_code=None, category=None, tags=[])
    assert header == "Notes | tags: none"


def test_long_text_is_split_and_each_chunk_is_bounded() -> None:
    # ~40 paragraphs of ~120 chars: several chunks at a 700-token target.
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 22 for i in range(40))
    chunks = build(text)
    assert len(chunks) > 1
    for chunk in chunks:
        # Header + body, allowing the overlap tail and a margin for word boundaries.
        assert len(chunk.text) < (TARGET_TOKENS * 4) + 2000  # type: ignore[attr-defined]
        assert chunk.text.startswith("CSC584 Lecture 1")  # type: ignore[attr-defined]


def test_chunks_overlap_so_a_split_fact_stays_visible() -> None:
    paragraphs = [f"Fact {i}: " + "x" * 400 for i in range(12)]
    chunks = build("\n\n".join(paragraphs))
    assert len(chunks) >= 2
    first_tail = chunks[0].text[-OVERLAP_TOKENS * 4 :]  # type: ignore[attr-defined]
    assert first_tail.strip() in chunks[1].text  # type: ignore[attr-defined]


def test_paragraph_boundary_is_preferred() -> None:
    text = "First paragraph here.\n\nSecond paragraph here."
    chunks = build(text)
    assert len(chunks) == 1
    assert "First paragraph here." in chunks[0].text  # type: ignore[attr-defined]


def test_long_single_paragraph_is_hard_cut() -> None:
    text = "sentence. " * 900  # no paragraph breaks at all
    chunks = build(text)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text  # type: ignore[attr-defined]


def test_ids_are_deterministic_and_indexed() -> None:
    text = "a" * 5000
    first = build(text)
    second = build(text)
    assert [c.id for c in first] == [c.id for c in second]  # type: ignore[attr-defined]
    assert [c.chunk_index for c in first] == list(range(len(first)))  # type: ignore[attr-defined]
    assert len({c.id for c in first}) == len(first)  # type: ignore[attr-defined]


def test_changing_text_changes_ids() -> None:
    one = build("alpha " * 100)
    two = build("beta " * 100)
    assert one[0].id != two[0].id  # type: ignore[attr-defined]


def test_chunk_id_formula_is_stable() -> None:
    digest = content_hash("hello")
    assert chunk_id("r1", 0, digest) == chunk_id("r1", 0, digest)
    assert chunk_id("r1", 0, digest) != chunk_id("r1", 1, digest)
    assert chunk_id("r1", 0, digest) != chunk_id("r2", 0, digest)


def test_metadata_is_copied_onto_every_chunk() -> None:
    chunks = build("text " * 4000)
    for chunk in chunks:
        assert chunk.resource_id == "9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d"  # type: ignore[attr-defined]
        assert chunk.course_code == "CSC584"  # type: ignore[attr-defined]
        assert chunk.category == "Lecture notes"  # type: ignore[attr-defined]
        assert chunk.tags == ["database", "sql"]  # type: ignore[attr-defined]
