"""`GET /companion/digest` and `POST|DELETE /companion/optin` (Option A).

The chat API only *serves* the digest: building it is a batch job
(`python -m app.companion.main`), so a slow platform read never blocks a page load.

The digest is read-once, like `GET /watch/cards`, so a reload does not re-show a
digest the student has already dismissed.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import Redis

from app.auth.crypto import TokenCipher
from app.auth.deps import AuthDep, SettingsDep
from app.auth.token import user_hash

router = APIRouter(prefix="/companion", tags=["companion"])

MAX_OPTIN_SECONDS = 30 * 24 * 60 * 60  # a month; the worker re-checks the token


class OptInRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ttlSeconds: int = Field(default=7 * 24 * 60 * 60, ge=900, le=MAX_OPTIN_SECONDS)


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


def _store(request: Request) -> Any:
    from app.companion.store import DigestStore

    return DigestStore(_redis(request))


@router.post("/optin", status_code=status.HTTP_204_NO_CONTENT)
async def opt_in(
    body: OptInRequest,
    request: Request,
    auth: AuthDep,
    settings: SettingsDep,
) -> Response:
    """Start receiving daily digests. The token is stored encrypted, as for watch."""
    hashed = user_hash(auth.sub, _pepper(settings))
    cipher = TokenCipher.from_base64(settings.session_key.get_secret_value())
    await _store(request).opt_in(hashed, cipher.encrypt(auth.token), body.ttlSeconds)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/optin", status_code=status.HTTP_204_NO_CONTENT)
async def opt_out(request: Request, auth: AuthDep, settings: SettingsDep) -> Response:
    hashed = user_hash(auth.sub, _pepper(settings))
    await _store(request).opt_out(hashed)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/digest")
async def digest(
    request: Request, auth: AuthDep, settings: SettingsDep
) -> dict[str, Any]:
    """The pending digest, or `{"digest": null}`.

    Null has two meanings the UI should not conflate: not opted in, and nothing to
    report. `optedIn` distinguishes them without exposing any student data.
    """
    hashed = user_hash(auth.sub, _pepper(settings))
    store = _store(request)
    optin = await store.optin_for(hashed)
    payload = await store.take_digest(hashed) if optin else None
    return {"optedIn": optin is not None, "digest": payload}
