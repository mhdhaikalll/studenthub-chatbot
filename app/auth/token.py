"""Bearer extraction and decode-only JWT verification.

The chatbot never signs a token (AGENTS.md §2.2). It decodes with the shared
`JWT_SECRET` only to learn `sub`, `exp` and `ver`, and refuses tokens whose `sub`
is not a UUID — a non-UUID `sub` could never belong to a platform user, and
forwarding it would only burn an upstream request to get a 401.
"""

from __future__ import annotations

import hashlib
import hmac
import uuid
from dataclasses import dataclass
from typing import Any, Final

import jwt
from jwt.exceptions import ExpiredSignatureError, InvalidTokenError

ALGORITHMS: Final = ["HS256"]
BEARER_PREFIX: Final = "bearer "


class InvalidToken(Exception):
    """Missing, malformed, expired or wrongly-typed token. Maps to 401."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class AuthContext:
    token: str
    sub: uuid.UUID


def extract_bearer(header: str | None) -> str:
    if not header:
        raise InvalidToken("missing authorization header")
    value = header.strip()
    if not value.lower().startswith(BEARER_PREFIX):
        # Reject basic auth and other schemes outright rather than guessing.
        raise InvalidToken("unsupported authorization scheme")
    token = value[len(BEARER_PREFIX) :].strip()
    if not token:
        raise InvalidToken("empty bearer token")
    return token


def decode_token(token: str, secret: str) -> AuthContext:
    try:
        claims: dict[str, Any] = jwt.decode(
            token,
            secret,
            algorithms=ALGORITHMS,
            options={"require": ["exp"]},
        )
    except ExpiredSignatureError as exc:
        raise InvalidToken("expired") from exc
    except InvalidTokenError as exc:
        raise InvalidToken("invalid signature or claims") from exc

    raw_sub = claims.get("sub")
    if not isinstance(raw_sub, str):
        raise InvalidToken("missing sub")
    try:
        sub = uuid.UUID(raw_sub)
    except ValueError as exc:
        raise InvalidToken("sub is not a UUID") from exc
    return AuthContext(token=token, sub=sub)


def user_hash(sub: uuid.UUID, pepper: str) -> str:
    """Redis sees only this; the raw `sub` is never a Redis key (spec §8.3)."""
    digest = hmac.new(pepper.encode(), str(sub).encode(), hashlib.sha256)
    return digest.hexdigest()


def from_authorization_header(header: str | None, secret: str) -> AuthContext:
    return decode_token(extract_bearer(header), secret)
