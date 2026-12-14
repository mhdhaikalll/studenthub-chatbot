"""The readiness checks that were silently green before.

`/readyz` used to ping only the database, so a reachable pgvector with no working
embedding provider reported healthy while every turn quietly fell back to keyword
search. These tests pin the corrected behaviour.
"""

from __future__ import annotations

import httpx
from asgi_lifespan import LifespanManager

from app.main import create_app
from tests.unit.test_app import make_settings
from tests.unit.test_writes import FakeRedis


class WorkingEmbedder:
    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 1536 for _ in texts]


class BrokenEmbedder:
    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("HTTP 404")


class WorkingStore:
    async def ping(self) -> None:
        return None

    async def assert_dimension(self, expected: int) -> None:
        return None


class MismatchedStore(WorkingStore):
    async def assert_dimension(self, expected: int) -> None:
        raise RuntimeError(
            f"resource_chunk.embedding is vector(3072) but EMBEDDING_DIM is {expected}"
        )


class NoAliveRedis(FakeRedis):
    async def ping(self) -> bool:
        return True


async def _readyz(monkeypatch, *, embedder, vectors) -> tuple[int, dict]:
    import app.main as main_module
    from app.clients.studenthub import StudentHubClient

    async def banner_ok(self) -> int:
        return 200

    monkeypatch.setattr(main_module.Redis, "from_url", lambda *a, **k: NoAliveRedis())
    monkeypatch.setattr(main_module, "build_embedder", lambda **_: embedder)
    monkeypatch.setattr(main_module, "PgVectorStore", lambda *a, **k: vectors)
    # The upstream probe must not depend on the network in a unit test.
    monkeypatch.setattr(StudentHubClient, "get_banner", banner_ok)
    app = create_app(make_settings(RETRIEVAL_MODE="hybrid"))
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://chat.test"
        ) as http:
            response = await http.get("/readyz")
    return response.status_code, response.json()


async def test_readyz_is_ok_when_every_dependency_works(monkeypatch) -> None:
    status, body = await _readyz(
        monkeypatch, embedder=WorkingEmbedder(), vectors=WorkingStore()
    )
    assert status == 200
    assert body["checks"]["embeddings"] == "ok"
    assert body["checks"]["embedding_dim"] == "ok"


async def test_a_broken_embedding_provider_is_reported(monkeypatch) -> None:
    """The exact failure that went unnoticed: DB fine, embedder 404."""
    status, body = await _readyz(
        monkeypatch, embedder=BrokenEmbedder(), vectors=WorkingStore()
    )
    assert status == 503
    assert body["status"] == "degraded"
    assert body["checks"]["vectors"] == "ok"
    assert body["checks"]["embeddings"] == "error"


async def test_a_schema_mismatch_is_reported(monkeypatch) -> None:
    status, body = await _readyz(
        monkeypatch, embedder=WorkingEmbedder(), vectors=MismatchedStore()
    )
    assert status == 503
    assert body["checks"]["embedding_dim"] == "error"


async def test_readyz_names_every_check(monkeypatch) -> None:
    _, body = await _readyz(
        monkeypatch, embedder=WorkingEmbedder(), vectors=WorkingStore()
    )
    assert set(body["checks"]) == {
        "redis",
        "upstream",
        "vectors",
        "embeddings",
        "embedding_dim",
        "lexical",
    }
