"""Deterministic chunking for content retrieval (spec 7.3).

Rules:
- target ~700 tokens, ~100 token overlap,
- split on paragraph boundaries, then sentences, then a hard cut,
- every chunk carries a header (`title | courseCode | category | tags: ...`) so a
  bare chunk is retrievable by course,
- ids are `sha256(resource_id|chunk_index|content_hash)`, so the same text with
  the same settings always produces the same ids and re-indexing is idempotent.

Token counts use `tiktoken` (the embedding model's tokenizer); the ratio helper
is used only by tests, so tests never depend on a downloaded tokenizer.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Final

TARGET_TOKENS: Final = 700
OVERLAP_TOKENS: Final = 100
CHARS_PER_TOKEN: Final = 4  # conservative fallback when no tokenizer is available

_PARAGRAPH_RE = re.compile(r"\n\s*\n")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    resource_id: str
    chunk_index: int
    content_hash: str
    text: str
    course_code: str | None
    category: str | None
    tags: list[str]


def make_header(
    *, title: str, course_code: str | None, category: str | None, tags: list[str]
) -> str:
    parts = [title.strip() or "Untitled"]
    if course_code:
        parts.append(course_code.strip())
    if category:
        parts.append(category.strip())
    parts.append("tags: " + ", ".join(tags) if tags else "tags: none")
    return " | ".join(parts)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_id(resource_id: str, index: int, text_hash: str) -> str:
    return hashlib.sha256(f"{resource_id}|{index}|{text_hash}".encode()).hexdigest()


def _split_units(text: str) -> list[str]:
    """Paragraphs first, then sentences. Long paragraphs become sentences."""
    units: list[str] = []
    for paragraph in _PARAGRAPH_RE.split(text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= TARGET_TOKENS * CHARS_PER_TOKEN:
            units.append(paragraph)
            continue
        for sentence in _SENTENCE_RE.split(paragraph):
            sentence = sentence.strip()
            if sentence:
                units.append(sentence)
    return units


def _hard_cut(unit: str, limit_chars: int) -> list[str]:
    return [unit[i : i + limit_chars] for i in range(0, len(unit), limit_chars)]


def chunk_text(
    text: str,
    *,
    resource_id: str,
    title: str,
    course_code: str | None = None,
    category: str | None = None,
    tags: list[str] | None = None,
    count_tokens: Any = None,
) -> list[Chunk]:
    """Split `text` into overlapping chunks. Empty text yields no chunks."""
    cleaned = text.strip()
    if not cleaned:
        return []

    tags = list(tags or [])
    token_count = count_tokens or (lambda value: max(1, len(value) // CHARS_PER_TOKEN))
    header = make_header(
        title=title, course_code=course_code, category=category, tags=tags
    )
    text_digest = content_hash(cleaned)
    target_chars = max(1, (TARGET_TOKENS - token_count(header)) * CHARS_PER_TOKEN)
    overlap_chars = max(0, OVERLAP_TOKENS * CHARS_PER_TOKEN)

    units: list[str] = []
    for unit in _split_units(cleaned):
        if len(unit) > target_chars:
            units.extend(_hard_cut(unit, target_chars))
        else:
            units.append(unit)

    bodies: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}" if current else unit
        if current and len(candidate) > target_chars:
            bodies.append(current)
            # Start the next chunk with the tail of the previous one so a fact
            # split across the boundary is still visible in both.
            tail = current[-overlap_chars:] if overlap_chars else ""
            current = f"{tail}\n\n{unit}".strip() if tail else unit
        else:
            current = candidate
    if current:
        bodies.append(current)

    chunks: list[Chunk] = []
    for index, body in enumerate(bodies):
        chunks.append(
            Chunk(
                id=chunk_id(resource_id, index, text_digest),
                resource_id=resource_id,
                chunk_index=index,
                content_hash=text_digest,
                text=f"{header}\n\n{body}",
                course_code=course_code,
                category=category,
                tags=tags,
            )
        )
    return chunks
