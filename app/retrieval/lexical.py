"""Full-text search over file excerpts: content retrieval with no embedder.

Semantic search is what the missing embedding provider would have given us for
"what did that paper say about transaction isolation?". PostgreSQL's own
full-text search covers most of it: the question is stemmed, stop words drop out,
and any file whose title, summary or excerpt shares the remaining terms is ranked.
It is weaker than embeddings on pure paraphrase, and the docs say so.

The store is owned by this service (`resource_text`, migration 003). `psycopg` is
synchronous, so every call goes through `asyncio.to_thread` (AGENTS.md 4.1).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Final

from psycopg import Connection, connect
from psycopg.types.json import Jsonb

SEARCH_LIMIT: Final = 5
SNIPPET_CHARS: Final = 1200


@dataclass(frozen=True, slots=True)
class LexicalDoc:
    resource_id: str
    content_hash: str
    title: str
    course_code: str | None
    category: str
    tags: list[str]
    excerpt: str
    truncated: bool
    summary: dict[str, Any] | None = None
    summary_text: str = ""
    summary_attempted: bool = False


@dataclass(frozen=True, slots=True)
class LexicalHit:
    resource_id: str
    title: str
    course_code: str | None
    truncated: bool
    snippet: str
    summary_text: str
    rank: float


class LexicalStore:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def _connect(self) -> Connection[Any]:
        return connect(self._dsn, autocommit=True, connect_timeout=5)

    async def ping(self) -> None:
        """Readiness: the table must exist, not just the server answer."""

        def run() -> None:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1 FROM resource_text LIMIT 1")

        await asyncio.wait_for(asyncio.to_thread(run), timeout=3)

    async def get_state(self, resource_id: str) -> tuple[str, bool] | None:
        """`(content_hash, summary_attempted)` for an indexed resource."""

        def run() -> tuple[str, bool] | None:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT content_hash, summary_attempted FROM resource_text "
                    "WHERE resource_id = %s",
                    (resource_id,),
                )
                row = cur.fetchone()
            return (str(row[0]), bool(row[1])) if row else None

        return await asyncio.to_thread(run)

    async def upsert(self, doc: LexicalDoc) -> None:
        def run() -> None:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO resource_text
                      (resource_id, content_hash, title, course_code, category,
                       tags, excerpt, truncated, summary, summary_text,
                       summary_attempted, indexed_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
                    ON CONFLICT (resource_id) DO UPDATE SET
                      content_hash = EXCLUDED.content_hash,
                      title = EXCLUDED.title,
                      course_code = EXCLUDED.course_code,
                      category = EXCLUDED.category,
                      tags = EXCLUDED.tags,
                      excerpt = EXCLUDED.excerpt,
                      truncated = EXCLUDED.truncated,
                      summary = EXCLUDED.summary,
                      summary_text = EXCLUDED.summary_text,
                      summary_attempted = EXCLUDED.summary_attempted,
                      indexed_at = now()
                    """,
                    (
                        doc.resource_id,
                        doc.content_hash,
                        doc.title,
                        doc.course_code,
                        doc.category,
                        doc.tags,
                        doc.excerpt,
                        doc.truncated,
                        Jsonb(doc.summary) if doc.summary is not None else None,
                        doc.summary_text,
                        doc.summary_attempted,
                    ),
                )

        await asyncio.to_thread(run)

    async def delete(self, resource_id: str) -> None:
        def run() -> None:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM resource_text WHERE resource_id = %s", (resource_id,)
                )

        await asyncio.to_thread(run)

    async def prune(self, keep_ids: list[str]) -> int:
        """Drop every row not in `keep_ids`: a deleted file must stop being served."""

        def run() -> int:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM resource_text "
                    "WHERE NOT (resource_id = ANY(%s::uuid[]))",
                    (keep_ids,),
                )
                return cur.rowcount

        return await asyncio.to_thread(run)

    async def count(self) -> int:
        def run() -> int:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM resource_text")
                row = cur.fetchone()
                return int(row[0]) if row else 0

        return await asyncio.to_thread(run)

    async def search(
        self,
        question: str,
        *,
        course_code: str | None = None,
        limit: int = SEARCH_LIMIT,
    ) -> list[LexicalHit]:
        """Rank files by how well their text matches the question.

        `plainto_tsquery` is injection-safe and ANDs the terms; a sentence
        rarely has a document containing *all* of its words, so the AND is
        rewritten to OR and `ts_rank_cd` ordering does the discrimination.
        """
        if not question.strip():
            return []

        def run() -> list[LexicalHit]:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    WITH q AS (
                      SELECT replace(
                        plainto_tsquery('english', %(q)s)::text, ' & ', ' | '
                      )::tsquery AS query
                    )
                    SELECT r.resource_id::text, r.title, r.course_code, r.truncated,
                           ts_headline(
                             'english', r.excerpt, q.query,
                             'StartSel="", StopSel="", MaxFragments=2, '
                             'MinWords=12, MaxWords=45'
                           ),
                           r.summary_text,
                           ts_rank_cd(r.tsv, q.query, 32)
                      FROM resource_text r, q
                     WHERE r.tsv @@ q.query
                       AND (%(course)s::text IS NULL OR r.course_code = %(course)s)
                     ORDER BY 7 DESC, r.indexed_at DESC
                     LIMIT %(limit)s
                    """,
                    {"q": question, "course": course_code, "limit": limit},
                )
                rows = cur.fetchall()
            return [
                LexicalHit(
                    resource_id=str(row[0]),
                    title=str(row[1]),
                    course_code=str(row[2]) if row[2] else None,
                    truncated=bool(row[3]),
                    snippet=str(row[4] or ""),
                    summary_text=str(row[5] or ""),
                    rank=float(row[6]),
                )
                for row in rows
            ]

        return await asyncio.to_thread(run)
