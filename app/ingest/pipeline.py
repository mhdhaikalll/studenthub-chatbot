"""Indexing pipeline: list resources, fetch excerpts, chunk, embed, upsert.

Kept free of argument parsing and of any process concerns, so it can be tested
against a real pgvector and a fake embedder, and driven by the CLI in `__main__`.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import asdict, dataclass
from typing import Any

from app.clients.studenthub import StudentHubClient
from app.ingest.sources import fetch_summary, iter_resources
from app.ingest.state import IngestState
from app.llm.client import LLMError
from app.llm.embedding import EmbeddingClient
from app.retrieval.chunker import chunk_text, content_hash
from app.retrieval.vectors import PgVectorStore


@dataclass
class IngestReport:
    scanned: int = 0
    indexed: int = 0
    skipped: int = 0
    empty: int = 0
    failed: int = 0
    chunks: int = 0

    def merge(self, other: IngestReport) -> None:
        self.scanned += other.scanned
        self.indexed += other.indexed
        self.skipped += other.skipped
        self.empty += other.empty
        self.failed += other.failed
        self.chunks += other.chunks

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Ingestor:
    def __init__(
        self,
        *,
        client: StudentHubClient,
        token: str,
        store: PgVectorStore,
        state: IngestState,
        embedder: EmbeddingClient,
        page_limit: int = 100,
    ) -> None:
        self._client = client
        self._token = token
        self._store = store
        self._state = state
        self._embedder = embedder
        self._page_limit = min(page_limit, 100)

    async def run(self, *, force: bool = False) -> IngestReport:
        report = IngestReport()
        async for page in iter_resources(
            self._client, self._token, page_limit=self._page_limit
        ):
            for resource in page:
                report.scanned += 1
                report.merge(await self.index_one(resource, force=force))
        return report

    async def index_one(
        self, resource: dict[str, Any], *, force: bool = False
    ) -> IngestReport:
        """Index one resource: a one-row report (ok, skipped, empty or failed)."""
        resource_id = str(resource["id"])
        report = IngestReport(scanned=1)
        try:
            summary = await fetch_summary(self._client, self._token, resource)
            if not summary.excerpt.strip():
                # Scanned or empty file: record it so a re-run does not retry forever.
                await self._store.delete_resource(resource_id)
                await self._state.record(resource_id, _text_hash(""), 0)
                report.empty = 1
                return report

            digest = content_hash(summary.excerpt)
            if not force and await self._state.is_current(resource_id, digest):
                report.skipped = 1
                return report

            chunks = chunk_text(
                summary.excerpt,
                resource_id=resource_id,
                title=summary.title,
                course_code=summary.course_code,
                category=summary.category,
                tags=summary.tags,
            )
            embeddings = await self._embedder.embed([chunk.text for chunk in chunks])
            written = await self._store.upsert(chunks, embeddings)
            await self._state.record(resource_id, digest, written)
            report.indexed = 1
            report.chunks = written
            return report
        except LLMError:
            # Provider failures are per-resource: the next pass retries, the rest
            # of the corpus still gets indexed.
            report.failed = 1
            return report
        except Exception:
            report.failed = 1
            return report


async def verify(store: PgVectorStore, state: IngestState) -> dict[str, int]:
    """Report what is indexed, change nothing."""
    await store.ping()
    return {
        "indexed_resources": await state.count(),
        "chunks": await store.count_chunks(),
    }


async def run_forever(
    ingestor: Ingestor, interval: int, *, force: bool = False
) -> IngestReport:
    """Compose mode: one pass every `interval` seconds, merging totals."""
    total = IngestReport()
    while True:
        total.merge(await ingestor.run(force=force))
        await asyncio.sleep(max(interval, 5))
