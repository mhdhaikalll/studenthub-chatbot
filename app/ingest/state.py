"""Which resources are indexed, at which content hash (spec 7.4 `ingest_state`).

The hash comparison is what makes re-runs idempotent: unchanged text means no
re-embedding and no writes at all.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from psycopg import Connection, connect


@dataclass(frozen=True, slots=True)
class IngestRecord:
    resource_id: str
    content_hash: str
    chunk_count: int


class IngestState:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def _connect(self) -> Connection[Any]:
        return connect(self._dsn, autocommit=True, connect_timeout=5)

    async def get(self, resource_id: str) -> IngestRecord | None:
        def run() -> IngestRecord | None:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT content_hash, chunk_count FROM ingest_state "
                    "WHERE resource_id = %s",
                    (resource_id,),
                )
                row = cur.fetchone()
            return IngestRecord(resource_id, row[0], int(row[1])) if row else None

        return await asyncio.to_thread(run)

    async def is_current(self, resource_id: str, text_hash: str) -> bool:
        record = await self.get(resource_id)
        return record is not None and record.content_hash == text_hash

    async def record(self, resource_id: str, text_hash: str, chunk_count: int) -> None:
        def run() -> None:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO ingest_state
                      (resource_id, content_hash, indexed_at, chunk_count)
                    VALUES (%s, %s, now(), %s)
                    ON CONFLICT (resource_id) DO UPDATE
                      SET content_hash = EXCLUDED.content_hash,
                          indexed_at = now(),
                          chunk_count = EXCLUDED.chunk_count
                    """,
                    (resource_id, text_hash, chunk_count),
                )

        await asyncio.to_thread(run)

    async def forget(self, resource_id: str) -> None:
        def run() -> None:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM ingest_state WHERE resource_id = %s", (resource_id,)
                )

        await asyncio.to_thread(run)

    async def count(self) -> int:
        def run() -> int:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM ingest_state")
                row = cur.fetchone()
                return int(row[0]) if row else 0

        return await asyncio.to_thread(run)
