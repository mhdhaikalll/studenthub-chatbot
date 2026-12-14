"""Shared retrieval value types.

`ChunkHit` lives here rather than in `vectors.py` so the pure fusion logic
(`search.py`) can be imported and unit-tested without a database driver.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ChunkHit:
    id: str
    resource_id: str
    chunk_index: int
    text: str
    course_code: str | None
    category: str | None
    tags: list[str]
    distance: float
