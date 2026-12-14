"""pgvector storage (spec 7.4). Owned by this service; never the platform DB.

`psycopg` is synchronous, so every call goes through `asyncio.to_thread`; nothing
blocking runs on the event loop (AGENTS.md 4.1). A query with no filter is still
bounded by `LIMIT`, and `course_code`/`tags` filters are pushed into SQL so the
HNSW index stays usable.
"""

from __future__ import annotations

import asyncio
from typing import Any, Final

from pgvector.psycopg import Vector, register_vector
from psycopg import Connection, connect

from app.retrieval.chunker import Chunk
from app.retrieval.types import ChunkHit

DEFAULT_TOP_K: Final = 20


class PgVectorStore:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def _connect(self) -> Connection[Any]:
        conn: Connection[Any] = connect(self._dsn, autocommit=True, connect_timeout=5)
        register_vector(conn)
        return conn

    async def ping(self) -> None:
        """Readiness probe: one round trip that fails fast when the store is down."""

        def run() -> None:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()

        await asyncio.wait_for(asyncio.to_thread(run), timeout=3)

    async def column_dimension(self) -> tuple[str, int] | None:
        """The declared width of `resource_chunk.embedding`, e.g. `("vector", 1536)`.

        Returns None when the table or column is missing, which is a schema that
        never ran rather than a mismatch to report as a number.
        """

        def run() -> tuple[str, int] | None:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT split_part(format_type(atttypid, atttypmod), '(', 1),
                           atttypmod
                      FROM pg_attribute
                     WHERE attrelid = to_regclass('resource_chunk')
                       AND attname = 'embedding'
                       AND NOT attisdropped
                    """
                )
                row = cur.fetchone()
            if not row or row[1] is None or row[1] < 0:
                return None
            return str(row[0]), int(row[1])

        return await asyncio.wait_for(asyncio.to_thread(run), timeout=3)

    async def assert_dimension(self, expected: int) -> None:
        """Raise when the table and EMBEDDING_DIM disagree.

        A mismatch makes every insert and every similarity query wrong, so it must
        stop the process at startup, not surface as a silently empty result set.
        """
        actual = await self.column_dimension()
        if actual is None:
            raise RuntimeError(
                "resource_chunk.embedding is missing: apply migrations/001_chunks.sql"
            )
        column_type, dim = actual
        if dim != expected:
            raise RuntimeError(
                f"resource_chunk.embedding is {column_type}({dim}) but "
                f"EMBEDDING_DIM is {expected}. Run migrations/002_vector_dim.sql "
                f"with -v dim={expected}, then re-index with "
                "`python -m app.ingest.cli backfill`."
            )
        if column_type not in {"vector", "halfvec"}:
            # Unknown type still works for plain SQL but likely has no index.
            raise RuntimeError(f"unexpected embedding column type {column_type}")

    async def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunk/embedding count mismatch")
        if not chunks:
            return 0

        def run() -> int:
            with (
                self._connect() as conn,
                conn.transaction(),
                conn.cursor() as cur,
            ):
                # Replace the resource's chunks wholesale: a shorter new version
                # must not leave orphaned tail chunks behind.
                resource_ids = sorted({chunk.resource_id for chunk in chunks})
                cur.executemany(
                    "DELETE FROM resource_chunk WHERE resource_id = %s",
                    [(rid,) for rid in resource_ids],
                )
                cur.executemany(
                    """
                        INSERT INTO resource_chunk
                          (id, resource_id, chunk_index, content_hash, course_code,
                           category, tags, text, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                    [
                        (
                            chunk.id,
                            chunk.resource_id,
                            chunk.chunk_index,
                            chunk.content_hash,
                            chunk.course_code,
                            chunk.category,
                            chunk.tags,
                            chunk.text,
                            Vector(embedding),
                        )
                        for chunk, embedding in zip(chunks, embeddings, strict=True)
                    ],
                )
            return len(chunks)

        return await asyncio.to_thread(run)

    async def query(
        self,
        embedding: list[float],
        *,
        top_k: int = DEFAULT_TOP_K,
        course_code: str | None = None,
        tags: list[str] | None = None,
    ) -> list[ChunkHit]:
        def run() -> list[ChunkHit]:
            sql = [
                "SELECT id, resource_id, chunk_index, text, course_code, category,",
                "tags, embedding <=> %s AS distance",
                "FROM resource_chunk",
            ]
            params: list[Any] = [Vector(embedding)]
            filters: list[str] = []
            if course_code:
                filters.append("course_code = %s")
                params.append(course_code)
            if tags:
                filters.append("tags && %s")
                params.append(list(tags))
            if filters:
                sql.append("WHERE " + " AND ".join(filters))
            sql.append("ORDER BY embedding <=> %s LIMIT %s")
            params.extend([Vector(embedding), top_k])

            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("\n".join(sql), params)
                rows = cur.fetchall()
            return [
                ChunkHit(
                    id=row[0],
                    resource_id=str(row[1]),
                    chunk_index=row[2],
                    text=row[3],
                    course_code=row[4],
                    category=row[5],
                    tags=list(row[6] or []),
                    distance=float(row[7]),
                )
                for row in rows
            ]

        return await asyncio.to_thread(run)

    async def count_chunks(self) -> int:
        def run() -> int:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM resource_chunk")
                row = cur.fetchone()
                return int(row[0]) if row else 0

        return await asyncio.to_thread(run)

    async def delete_resource(self, resource_id: str) -> int:
        def run() -> int:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM resource_chunk WHERE resource_id = %s", (resource_id,)
                )
                return int(cur.rowcount or 0)

        return await asyncio.to_thread(run)
