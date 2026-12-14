"""App factory, health probes and the shared-client lifespan.

Driven through the ASGI lifespan + `httpx.ASGITransport` rather than Starlette's
`TestClient`, whose dependency set is deprecated in this environment.
"""

from __future__ import annotations

import base64
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx
from asgi_lifespan import LifespanManager

from app.main import create_app
from app.settings import Settings

SESSION_KEY = base64.b64encode(os.urandom(32)).decode()


def make_settings(**overrides: str) -> Settings:
    env = {
        "API_BASE_URL": "http://api.test",
        "JWT_SECRET": "a-sufficiently-long-secret",
        "REDIS_URL": "redis://127.0.0.1:6379/1",
        "VECTOR_URL": "postgresql://chatbot:chatbot@vectors:5432/chatbot_vectors",
        "EMBEDDING_MODEL": "text-embedding-3-small",
        "EMBEDDING_DIM": "1536",
        "LLM_PROVIDER": "openai",
        "LLM_MODEL": "gpt-4o-mini",
        "LLM_API_KEY": "sk-test",
        "SESSION_KEY": SESSION_KEY,
        "CORS_ORIGIN": "http://localhost:5173, http://app.local",
        "LOG_LEVEL": "CRITICAL",
    }
    env.update(overrides)
    return Settings(**env)


class FakeRedis:
    def __init__(self, *, healthy: bool = True) -> None:
        self.healthy = healthy
        self.closed = False

    async def ping(self) -> bool:
        if not self.healthy:
            raise ConnectionError("redis is down")
        return True

    async def aclose(self) -> None:
        self.closed = True


class Harness:
    def __init__(self, app: Any, http: httpx.AsyncClient, redis: FakeRedis) -> None:
        self.app = app
        self.http = http
        self.redis = redis

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self.http.get(url, **kwargs)

    async def options(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self.http.options(url, **kwargs)


async def _start(
    monkeypatch: pytest.MonkeyPatch, healthy: bool
) -> AsyncIterator[Harness]:
    import app.main as main_module

    created: list[FakeRedis] = []

    def factory(*_args: Any, **_kwargs: Any) -> FakeRedis:
        redis = FakeRedis(healthy=healthy)
        created.append(redis)
        return redis

    monkeypatch.setattr(main_module.Redis, "from_url", factory)
    # The default mode is keyword, which has no vector dependency on purpose;
    # these probes are about the hybrid deployment, so ask for it explicitly.
    app = create_app(make_settings(RETRIEVAL_MODE="hybrid"))
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://chatbot.test"
        ) as http:
            yield Harness(app, http, created[0])


@pytest.fixture
async def harness(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Harness]:
    async for item in _start(monkeypatch, healthy=True):
        yield item


@pytest.fixture
async def broken_redis(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Harness]:
    async for item in _start(monkeypatch, healthy=False):
        yield item


async def test_healthz_is_ok_without_dependencies(harness: Harness) -> None:
    response = await harness.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_readyz_probes_redis_upstream_and_vectors(harness: Harness) -> None:
    with respx.mock:
        respx.get("http://api.test/").mock(return_value=httpx.Response(200, text="ok"))
        response = await harness.get("/readyz")
    body = response.json()
    assert body["checks"]["redis"] == "ok"
    assert body["checks"]["upstream"] == "ok"
    # Since P2 the vector store is real, so an unreachable database is a failure
    # rather than "not configured": the harness points at a closed port.
    assert body["checks"]["vectors"] == "error"
    assert response.status_code == 503
    assert body["status"] == "degraded"


async def test_readyz_fails_cleanly_when_redis_is_down(broken_redis: Harness) -> None:
    with respx.mock:
        respx.get("http://api.test/").mock(return_value=httpx.Response(200, text="ok"))
        response = await broken_redis.get("/readyz")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["checks"]["redis"] == "error"


async def test_readyz_reports_upstream_error(harness: Harness) -> None:
    with respx.mock:
        respx.get("http://api.test/").mock(return_value=httpx.Response(500, json={}))
        response = await harness.get("/readyz")
    assert response.status_code == 503
    assert response.json()["checks"]["upstream"] == "error"


async def test_lifespan_creates_one_shared_http_client(harness: Harness) -> None:
    state = harness.app.state
    assert isinstance(state.http, httpx.AsyncClient)
    assert state.client is not None
    assert not state.http.is_closed
    assert not harness.redis.closed


async def test_lifespan_closes_clients_on_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async for harness in _start(monkeypatch, healthy=True):
        http = harness.app.state.http
        redis = harness.redis
    assert http.is_closed
    assert redis.closed


async def test_metrics_endpoint_is_exposed(harness: Harness) -> None:
    await harness.get("/healthz")
    response = await harness.get("/metrics")
    assert response.status_code == 200
    assert "http_request" in response.text


async def test_cors_allows_the_configured_origin(harness: Harness) -> None:
    response = await harness.options(
        "/healthz",
        headers={"Origin": "http://app.local", "Access-Control-Request-Method": "GET"},
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://app.local"
    assert response.headers["access-control-allow-credentials"] == "true"


async def test_cors_rejects_an_unlisted_origin(harness: Harness) -> None:
    response = await harness.options(
        "/healthz",
        headers={
            "Origin": "http://evil.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" not in response.headers
