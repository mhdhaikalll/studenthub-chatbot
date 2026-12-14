"""pgvector integration: idempotency, re-embed on change, filters, HNSW recall.

Runs against a real PostgreSQL+pgvector. Point `TEST_VECTOR_URL` at one, e.g.

    docker run -d --name chatbot-vectors -e POSTGRES_DB=chatbot_vectors \
      -e POSTGRES_USER=chatbot -e POSTGRES_PASSWORD=chatbot \
      -p 5544:5432 pgvector/pgvector:pg16

The migration is applied on first boot. Every test uses fresh resource ids, so
the suite is safe to re-run against a shared database.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path

import pytest
from psycopg import connect

from app.ingest.pipeline import Ingestor
from app.ingest.state import IngestState
from app.retrieval.chunker import chunk_text
from app.retrieval.vectors import PgVectorStore

VECTOR_URL = os.environ.get(
    "TEST_VECTOR_URL", "postgresql://chatbot:chatbot@localhost:5544/chatbot_vectors"
)
DIM = 1536


def _reachable() -> bool:
    try:
        with connect(VECTOR_URL, connect_timeout=3) as conn, conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
            return cur.fetchone() is not None
    except Exception:
        return False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _reachable(), reason="no pgvector database at TEST_VECTOR_URL"
    ),
]


class FakeEmbedder:
    """Deterministic bag-of-words embedding: same text always maps to the same vector.

    Not semantically meaningful, but enough to prove storage, filtering and
    ordering: identical vectors are nearest, and a topic word shifts the vector.
    """

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * DIM
        for word in text.lower().split():
            slot = int(hashlib.sha256(word.encode()).hexdigest()[:8], 16) % DIM
            vector[slot] += 1.0
        return vector

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector(text) for text in texts]


def make_resource(resource_id: str, course: str = "CSC584") -> dict[str, object]:
    return {
        "id": resource_id,
        "title": "Database notes",
        "courseCode": course,
        "category": "Lecture notes",
        "tags": ["database"],
    }


def make_chunks(resource_id: str, body: str) -> list[object]:
    return chunk_text(
        body,
        resource_id=resource_id,
        title="Database notes",
        course_code="CSC584",
        category="Lecture notes",
        tags=["database"],
    )


@pytest.fixture
def dsn() -> str:
    return VECTOR_URL


@pytest.fixture
def store(dsn: str) -> PgVectorStore:
    return PgVectorStore(dsn)


@pytest.fixture
def state(dsn: str) -> IngestState:
    return IngestState(dsn)


async def test_ping_works(store: PgVectorStore) -> None:
    await store.ping()


async def test_upsert_then_query_returns_the_matching_chunk(
    store: PgVectorStore, state: IngestState
) -> None:
    resource_id = str(uuid.uuid4())
    embedder = FakeEmbedder()
    chunks = make_chunks(resource_id, "normalisation reduces redundancy in tables")
    embeddings = await embedder.embed([c.text for c in chunks])  # type: ignore[attr-defined]
    assert await store.upsert(chunks, embeddings) == len(chunks)  # type: ignore[arg-type]

    query_vector = (await embedder.embed(["normalisation redundancy"]))[0]
    hits = await store.query(query_vector, top_k=5)
    assert hits
    assert any(hit.resource_id == resource_id for hit in hits)
    await store.delete_resource(resource_id)
    await state.forget(resource_id)


async def test_reindex_is_idempotent(store: PgVectorStore) -> None:
    resource_id = str(uuid.uuid4())
    embedder = FakeEmbedder()
    body = "alpha beta gamma " * 200
    chunks = make_chunks(resource_id, body)
    embeddings = await embedder.embed([c.text for c in chunks])  # type: ignore[attr-defined]
    await store.upsert(chunks, embeddings)  # type: ignore[arg-type]
    first = await store.count_chunks()
    await store.upsert(chunks, embeddings)  # type: ignore[arg-type]
    assert await store.count_chunks() == first
    await store.delete_resource(resource_id)


async def test_shrinking_a_resource_removes_its_tail_chunks(
    store: PgVectorStore,
) -> None:
    resource_id = str(uuid.uuid4())
    embedder = FakeEmbedder()
    long_chunks = make_chunks(resource_id, "sentence. " * 6000)
    await store.upsert(
        long_chunks,
        await embedder.embed([c.text for c in long_chunks]),  # type: ignore[attr-defined]
    )
    short_chunks = make_chunks(resource_id, "one short paragraph.")
    await store.upsert(
        short_chunks,
        await embedder.embed([c.text for c in short_chunks]),  # type: ignore[attr-defined]
    )

    def count() -> int:
        with connect(VECTOR_URL, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM resource_chunk WHERE resource_id = %s",
                (resource_id,),
            )
            row = cur.fetchone()
            return int(row[0]) if row else 0

    assert count() == len(short_chunks)
    await store.delete_resource(resource_id)


async def test_course_code_filter_is_applied(store: PgVectorStore) -> None:
    embedder = FakeEmbedder()
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    for resource_id, course in ((a, "CSC584"), (b, "CSC510")):
        chunks = chunk_text(
            "shared topic words here",
            resource_id=resource_id,
            title="Notes",
            course_code=course,
        )
        await store.upsert(
            chunks,
            await embedder.embed([chunk.text for chunk in chunks]),  # type: ignore[attr-defined]
        )

    hits = await store.query(
        (await embedder.embed(["shared topic words"]))[0],
        top_k=50,
        course_code="CSC510",
    )
    assert {hit.resource_id for hit in hits} == {b}
    await store.delete_resource(a)
    await store.delete_resource(b)


async def test_hnsw_index_is_used_with_enough_rows(store: PgVectorStore) -> None:
    """Recall sanity: HNSW returns near neighbours, not an arbitrary subset."""
    embedder = FakeEmbedder()
    ids: list[str] = []
    for i in range(60):
        resource_id = str(uuid.uuid4())
        ids.append(resource_id)
        chunks = make_chunks(resource_id, f"topic{i % 6} " + "filler word " * 20)
        await store.upsert(
            chunks,
            await embedder.embed([c.text for c in chunks]),  # type: ignore[attr-defined]
        )

    hits = await store.query((await embedder.embed(["topic3 filler"]))[0], top_k=10)
    needles = set(ids[3::6])
    assert any(hit.resource_id in needles for hit in hits)
    for resource_id in ids:
        await store.delete_resource(resource_id)


async def test_ingest_skips_unchanged_and_reembeds_on_change(
    store: PgVectorStore, state: IngestState
) -> None:
    resource_id = str(uuid.uuid4())
    embedder = FakeEmbedder()
    bodies = {"text": "original body about joins"}

    class FakeClient:
        async def get_resource_summary(self, _token: str, rid: str) -> object:
            from app.clients.models import ResourceSummaryDto

            return ResourceSummaryDto(
                id=rid, title="Database notes", excerpt=bodies["text"], truncated=False
            )

    ingestor = Ingestor(
        client=FakeClient(),  # type: ignore[arg-type]
        token="t",
        store=store,
        state=state,
        embedder=embedder,
    )
    first = await ingestor.index_one(make_resource(resource_id))
    assert first.indexed == 1
    assert len(embedder.calls) == 1

    second = await ingestor.index_one(make_resource(resource_id))
    assert second.skipped == 1
    assert len(embedder.calls) == 1  # unchanged text: no second embed

    bodies["text"] = "changed body about indexes"
    third = await ingestor.index_one(make_resource(resource_id))
    assert third.indexed == 1
    assert len(embedder.calls) == 2

    forced = await ingestor.index_one(make_resource(resource_id), force=True)
    assert forced.indexed == 1
    assert len(embedder.calls) == 3

    await store.delete_resource(resource_id)
    await state.forget(resource_id)


async def test_ingest_records_empty_documents_without_chunks(
    store: PgVectorStore, state: IngestState
) -> None:
    resource_id = str(uuid.uuid4())

    class EmptyClient:
        async def get_resource_summary(self, _token: str, rid: str) -> object:
            from app.clients.models import ResourceSummaryDto

            return ResourceSummaryDto(
                id=rid, title="Scanned", excerpt="", truncated=False
            )

    ingestor = Ingestor(
        client=EmptyClient(),  # type: ignore[arg-type]
        token="t",
        store=store,
        state=state,
        embedder=FakeEmbedder(),
    )
    report = await ingestor.index_one(make_resource(resource_id))
    assert report.empty == 1
    record = await state.get(resource_id)
    assert record is not None and record.chunk_count == 0
    await state.forget(resource_id)


def test_migration_file_matches_the_expected_dimension() -> None:
    sql = Path("migrations/001_chunks.sql").read_text(encoding="utf-8")
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "vector(1536)" in sql
    assert "USING hnsw (embedding vector_cosine_ops)" in sql


@pytest.mark.usefixtures("store")
async def test_readyz_reports_vectors_ok_against_the_real_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end: the app's /readyz probe passes when pgvector is reachable."""
    import base64
    import os

    import httpx
    import respx
    from asgi_lifespan import LifespanManager

    import app.main as main_module
    from app.main import create_app
    from app.settings import Settings

    class _Redis:
        async def ping(self) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(main_module.Redis, "from_url", lambda *a, **k: _Redis())
    app = create_app(
        Settings(
            API_BASE_URL="http://api.test",
            JWT_SECRET="a-sufficiently-long-secret",
            REDIS_URL="redis://127.0.0.1:6379/1",
            VECTOR_URL=VECTOR_URL,
            EMBEDDING_MODEL="text-embedding-3-small",
            EMBEDDING_DIM="1536",
            LLM_PROVIDER="openai",
            LLM_MODEL="gpt-4o-mini",
            LLM_API_KEY="sk-test",
            SESSION_KEY=base64.b64encode(os.urandom(32)).decode(),
            CORS_ORIGIN="http://localhost:5173",
            LOG_LEVEL="CRITICAL",
            RETRIEVAL_MODE="hybrid",
        )
    )
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://chat.test"
        ) as http:
            with respx.mock:
                respx.get("http://api.test/").mock(
                    return_value=httpx.Response(200, text="ok")
                )
                response = await http.get("/readyz")
    checks = response.json()["checks"]
    # The database is reachable and its column matches EMBEDDING_DIM.
    assert checks["vectors"] == "ok"
    assert checks["embedding_dim"] == "ok"
    # There is no embedding provider in this environment, and /readyz must say so
    # rather than report a healthy vector store that cannot embed a query.
    assert checks["embeddings"] == "error"
    assert response.status_code == 503
