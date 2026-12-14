"""FastAPI dependencies. Auth is resolved from settings, never from the global scope."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from app.auth.token import AuthContext, InvalidToken, from_authorization_header
from app.settings import Settings, get_settings


def get_app_settings(request: Request) -> Settings:
    # The app's resolved settings, so an injected test configuration is honoured
    # instead of the process-wide cache.
    settings = getattr(request.app.state, "settings", None)
    if isinstance(settings, Settings):
        return settings
    return get_settings()


SettingsDep = Annotated[Settings, Depends(get_app_settings)]


async def require_auth(request: Request, settings: SettingsDep) -> AuthContext:
    header = request.headers.get("authorization")
    secret = settings.jwt_secret.get_secret_value()
    try:
        return from_authorization_header(header, secret)
    except InvalidToken as exc:
        # Coarse reasons only: never echo a token, header or claim value.
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "AUTH_EXPIRED", "reason": exc.reason},
            headers={"WWW-Authenticate": "Bearer"},
        ) from None


AuthDep = Annotated[AuthContext, Depends(require_auth)]
