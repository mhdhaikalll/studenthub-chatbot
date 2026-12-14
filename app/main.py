"""FastAPI application factory.

Owns exactly one shared `httpx.AsyncClient` and one Redis client for the process
lifespan (spec §16 graceful shutdown). Nothing else in the app creates clients.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator
from redis.asyncio import Redis

from app.api import chat, companion, health, session, watch
from app.clients.studenthub import StudentHubClient
from app.llm.embedding import build_embedder
from app.obs.logging import configure_logging, get_logger
from app.retrieval.lexical import LexicalStore
from app.retrieval.vectors import PgVectorStore
from app.settings import Settings, get_settings

LOGGER: Final = get_logger("app.main")
STATIC_DIR: Final = Path(__file__).parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    # Read eagerly so a bad configuration refuses to start rather than failing
    # on the first request.
    resolved = settings or get_settings()
    configure_logging(resolved.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        http = httpx.AsyncClient(
            timeout=resolved.upstream_timeout_seconds,
            limits=httpx.Limits(max_connections=50, max_keepalive_connections=10),
        )
        redis = Redis.from_url(
            resolved.redis_url.get_secret_value(),
            decode_responses=True,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
        )

        app.state.settings = resolved
        app.state.http = http
        app.state.redis = redis
        app.state.client = StudentHubClient(
            http, resolved.api_base_url, resolved.upstream_timeout_seconds
        )
        # A real pgvector store: /readyz and retrieval both use it (P2).
        app.state.vectors = PgVectorStore(resolved.vector_url.get_secret_value())
        app.state.lexical = (
            LexicalStore(resolved.vector_url.get_secret_value())
            if resolved.lexical_index_enabled
            else None
        )
        # One embedder for the process: ingest, retrieval and /readyz share it so a
        # provider change is one config change, and the probe exercises the same
        # code path a turn does.
        app.state.embedder = build_embedder(
            provider=resolved.embedding_provider,
            model=resolved.embedding_model,
            api_key=resolved.effective_embedding_api_key,
            dimension=resolved.embedding_dim,
            api_base=resolved.effective_embedding_base_url,
        )
        # A schema/model mismatch makes every insert and query wrong, so it is
        # logged loudly and surfaced by /readyz. It does not abort startup: a
        # vector-store outage must not take the whole chat down, and /readyz
        # already fails closed for routing.
        try:
            await app.state.vectors.assert_dimension(resolved.embedding_dim)
        except Exception as exc:
            LOGGER.error("vector_schema_check_failed", detail=str(exc))
        LOGGER.info(
            "chatbot_started",
            api_base_url=resolved.api_base_url,
            llm_model=resolved.llm_model,
            embedding_model=resolved.embedding_model,
            embedding_dim=resolved.embedding_dim,
        )
        try:
            yield
        finally:
            await redis.aclose()
            await http.aclose()
            LOGGER.info("chatbot_stopped")

    app = FastAPI(
        title="StudentHub Chatbot",
        version="0.1.0",
        docs_url="/docs",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Accept", "Last-Event-ID"],
        expose_headers=["X-Session-Id", "X-Turn-Id", "X-Request-Id"],
    )

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(session.router)
    app.include_router(watch.router)
    app.include_router(companion.router)
    app.mount(
        "/reference", StaticFiles(directory=STATIC_DIR, html=True), name="reference"
    )
    Instrumentator().instrument(app).expose(
        app, endpoint="/metrics", include_in_schema=False
    )

    @app.exception_handler(Exception)
    async def _unhandled(_request: Request, exc: Exception) -> JSONResponse:
        # Never surface a traceback or an upstream body to the caller.
        LOGGER.error("unhandled_error", error_type=type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "code": "UPSTREAM_UNAVAILABLE",
                "userMessage": "Something went wrong. Please try again.",
            },
        )

    return app


def app_factory() -> FastAPI:
    """ASGI factory (`uvicorn app.main:app_factory --factory`).

    Importing `app.main` must stay side-effect free so tests and tooling can load
    the module without a populated environment; the fail-fast settings check runs
    when the app is actually created.
    """
    return create_app()
