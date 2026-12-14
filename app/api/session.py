"""`GET|DELETE /chat/session/{id}` — rehydrate after a reload, or discard (§9.1).

Both routes are owner-checked through `user_hash`; another user's session is a
`403`, an expired one is a `404`, and neither leaks whether the id ever existed.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response, status
from redis.asyncio import Redis

from app.api.session_store import SessionForbidden, SessionNotFound, SessionStore
from app.auth.deps import AuthDep, SettingsDep
from app.auth.token import user_hash

router = APIRouter(prefix="/chat/session", tags=["chat"])


def _deps(request: Request, settings: Any) -> SessionStore:
    redis: Redis | None = getattr(request.app.state, "redis", None)
    if redis is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "UPSTREAM_UNAVAILABLE"},
        )
    return SessionStore(redis, ttl_seconds=settings.session_ttl_seconds)


@router.get("/{session_id}")
async def get_session(
    session_id: str,
    request: Request,
    auth: AuthDep,
    settings: SettingsDep,
) -> dict[str, Any]:
    store = _deps(request, settings)
    hashed = user_hash(auth.sub, _pepper(settings))
    try:
        session = await store.get(session_id, hashed)
    except SessionNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail={"code": "NOT_FOUND"}
        ) from None
    except SessionForbidden:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail={"code": "FORBIDDEN"}
        ) from None
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "UPSTREAM_UNAVAILABLE"},
        ) from None
    # Only plain text turns are exposed; pending writes stay server-side.
    return {
        "sessionId": session.session_id,
        "turns": [
            {"role": turn.get("role"), "text": turn.get("text")}
            for turn in session.turns
            if turn.get("role") in {"user", "assistant"}
        ],
    }


@router.delete("/{session_id}")
async def delete_session(
    session_id: str,
    request: Request,
    auth: AuthDep,
    settings: SettingsDep,
) -> Response:
    store = _deps(request, settings)
    hashed = user_hash(auth.sub, _pepper(settings))
    try:
        await store.delete(session_id, hashed)
    except SessionNotFound:
        # Deleting an already-gone conversation is the desired end state.
        await _drop_pending(request, session_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except SessionForbidden:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail={"code": "FORBIDDEN"}
        ) from None
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "UPSTREAM_UNAVAILABLE"},
        ) from None
    # A discarded conversation must not leave an approvable write behind.
    await _drop_pending(request, session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


async def _drop_pending(request: Request, session_id: str) -> None:
    redis = getattr(request.app.state, "redis", None)
    if redis is None:
        return
    from app.agent.confirm import PendingStore

    try:
        await PendingStore(redis).clear(session_id)
    except Exception:
        return


def _pepper(settings: Any) -> str:
    secret = settings.session_pepper or settings.session_key
    return str(secret.get_secret_value())
