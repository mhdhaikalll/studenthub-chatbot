"""`POST|DELETE /watch/optin` and `GET /watch/cards` (spec 9.4).

The watch *worker* is a separate process, so the web process only records the
opt-in in Redis (encrypted token) and reads whatever cards the worker queued. No
socket is opened here, which keeps the chat API free of long-lived connections.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import Redis

from app.auth.crypto import TokenCipher
from app.auth.deps import AuthDep, SettingsDep
from app.auth.token import user_hash

router = APIRouter(prefix="/watch", tags=["watch"])

MAX_OPTIN_SECONDS = 8 * 60 * 60  # never outlive a working day's session


class OptInRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ttlSeconds: int = Field(default=3600, ge=60, le=MAX_OPTIN_SECONDS)


def _redis(request: Request) -> Redis:
    redis: Redis | None = getattr(request.app.state, "redis", None)
    if redis is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "UPSTREAM_UNAVAILABLE"},
        )
    return redis


def _pepper(settings: Any) -> str:
    secret = settings.session_pepper or settings.session_key
    return str(secret.get_secret_value())


@router.post("/optin", status_code=status.HTTP_204_NO_CONTENT)
async def opt_in(
    body: OptInRequest,
    request: Request,
    auth: AuthDep,
    settings: SettingsDep,
) -> Response:
    if settings.watch_max_connections <= 0:
        # Refuse rather than accept an opt-in nothing will ever honour.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "FORBIDDEN", "userMessage": "Proactive notices are off."},
        )
    from app.watch.main import OptInStore

    hashed = user_hash(auth.sub, _pepper(settings))
    # The token is stored encrypted: the worker needs it to open the socket, and
    # that is the only reason any copy exists.
    cipher = TokenCipher.from_base64(settings.session_key.get_secret_value())
    await OptInStore(_redis(request)).add(
        hashed, cipher.encrypt(auth.token), body.ttlSeconds
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/optin", status_code=status.HTTP_204_NO_CONTENT)
async def opt_out(request: Request, auth: AuthDep, settings: SettingsDep) -> Response:
    from app.watch.main import OptInStore

    hashed = user_hash(auth.sub, _pepper(settings))
    store = OptInStore(_redis(request))
    await store.remove(hashed)
    await _redis(request).delete(f"watch:queue:{hashed}")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/cards")
async def cards(
    request: Request, auth: AuthDep, settings: SettingsDep
) -> dict[str, Any]:
    """The newest queued card, if any. The UI pulls on open and after reload."""
    hashed = user_hash(auth.sub, _pepper(settings))
    raw = await _redis(request).get(f"watch:queue:{hashed}")
    if not raw:
        return {"card": None}
    try:
        card = json.loads(raw)
    except ValueError:
        return {"card": None}
    # Reading consumes: a card is shown once, not replayed on every reload.
    await _redis(request).delete(f"watch:queue:{hashed}")
    return {"card": card}
