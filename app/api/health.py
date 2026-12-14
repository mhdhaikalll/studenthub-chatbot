"""Liveness and readiness (spec 9.1).

`/healthz` answers without touching dependencies. `/readyz` pings Redis, the
vector store, the embedding provider and the platform banner, and reports 503
with the failing probes so a deploy can be rolled back without reading logs.

The embedding probe is separate from the vector probe on purpose: a reachable
database with a broken embedding provider is functionally degraded (keyword-only
retrieval), and a single "vectors: ok" would hide that.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Request, Response, status

router = APIRouter(tags=["health"])


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


async def _probe_redis(redis: Any) -> str:
    if redis is None:
        return "not_configured"
    try:
        await asyncio.wait_for(redis.ping(), timeout=2.0)
    except (TimeoutError, OSError, ValueError):
        return "error"
    except Exception:
        return "error"
    return "ok"


async def _probe_vectors(request: Request) -> str:
    if _mode(request) != "hybrid":
        return "disabled"
    vector = getattr(request.app.state, "vectors", None)
    if vector is None:
        return "not_configured"
    try:
        await asyncio.wait_for(vector.ping(), timeout=2.0)
    except Exception:
        return "error"
    return "ok"


async def _probe_embedding_dimension(request: Request) -> str:
    """The table and EMBEDDING_DIM must agree; a mismatch corrupts every query.

    Only meaningful when vectors are in use, so keyword mode reports `disabled`.
    """
    if _mode(request) != "hybrid":
        return "disabled"
    vector = getattr(request.app.state, "vectors", None)
    settings = getattr(request.app.state, "settings", None)
    if vector is None or settings is None:
        return "not_configured"
    try:
        await asyncio.wait_for(
            vector.assert_dimension(settings.embedding_dim), timeout=3.0
        )
    except Exception:
        return "error"
    return "ok"


def _mode(request: Request) -> str:
    settings = getattr(request.app.state, "settings", None)
    return str(getattr(settings, "retrieval_mode", "keyword"))


async def _probe_embeddings(request: Request) -> str:
    """Embed one short string.

    Only meaningful in hybrid mode. In keyword mode there is deliberately no
    embedding provider, so this reports `not_configured` (healthy) rather than a
    fault: a deliberate deployment must not look broken.
    """
    if _mode(request) != "hybrid":
        return "disabled"
    embedder = getattr(request.app.state, "embedder", None)
    if embedder is None:
        return "not_configured"
    try:
        vectors = await asyncio.wait_for(
            embedder.embed(["readiness probe"]), timeout=8.0
        )
        if not vectors or not vectors[0]:
            return "error"
    except Exception:
        return "error"
    return "ok"


async def _probe_lexical(request: Request) -> str:
    """The content index is optional; when the operator enabled it, it must work."""
    lexical = getattr(request.app.state, "lexical", None)
    if lexical is None:
        return "disabled"
    try:
        await asyncio.wait_for(lexical.ping(), timeout=2.0)
    except Exception:
        return "error"
    return "ok"


async def _probe_upstream(request: Request) -> str:
    client = getattr(request.app.state, "client", None)
    if client is None:
        return "not_configured"
    try:
        await asyncio.wait_for(client.get_banner(), timeout=3.0)
    except Exception:
        return "error"
    return "ok"


@router.get("/readyz")
async def readyz(request: Request, response: Response) -> dict[str, Any]:
    checks = {
        "redis": await _probe_redis(getattr(request.app.state, "redis", None)),
        "upstream": await _probe_upstream(request),
        "vectors": await _probe_vectors(request),
        "embeddings": await _probe_embeddings(request),
        "embedding_dim": await _probe_embedding_dimension(request),
        "lexical": await _probe_lexical(request),
    }
    # `disabled` is healthy: the component is not part of this deployment.
    ready = all(
        result in {"ok", "not_configured", "disabled"} for result in checks.values()
    )
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "ok" if ready else "degraded", "checks": checks}
