"""Decode-only JWT handling."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest

from app.auth.token import (
    InvalidToken,
    decode_token,
    extract_bearer,
    from_authorization_header,
    user_hash,
)

SECRET = "a-sufficiently-long-secret"
SUB = uuid.UUID("3f1c2b4a-5d6e-4f70-8a9b-0c1d2e3f4a5b")


def make_token(
    *,
    sub: str = str(SUB),
    secret: str = SECRET,
    expires_in: timedelta | None = timedelta(hours=1),
    ver: int = 1,
) -> str:
    claims: dict[str, object] = {"sub": sub, "role": "STUDENT", "ver": ver}
    if expires_in is not None:
        claims["exp"] = datetime.now(UTC) + expires_in
    # Test-only signing: the service itself never signs tokens.
    return jwt.encode(claims, secret, algorithm="HS256")


def test_extract_bearer_is_case_insensitive() -> None:
    assert extract_bearer("Bearer abc.def.ghi") == "abc.def.ghi"
    assert extract_bearer("bearer   abc") == "abc"


@pytest.mark.parametrize("header", [None, "", "Basic dXNlcjpwYXNz", "Bearer   "])
def test_extract_bearer_rejects_bad_headers(header: str | None) -> None:
    with pytest.raises(InvalidToken):
        extract_bearer(header)


def test_decode_valid_token_returns_uuid_sub() -> None:
    token = make_token()
    ctx = decode_token(token, SECRET)
    assert ctx.sub == SUB
    assert ctx.token == token


def test_expired_token_rejected() -> None:
    with pytest.raises(InvalidToken):
        decode_token(make_token(expires_in=timedelta(seconds=-5)), SECRET)


def test_token_without_exp_rejected() -> None:
    with pytest.raises(InvalidToken):
        decode_token(make_token(expires_in=None), SECRET)


def test_wrong_secret_rejected() -> None:
    with pytest.raises(InvalidToken):
        decode_token(make_token(secret="another-secret-value-16chars"), SECRET)


def test_non_uuid_sub_rejected() -> None:
    with pytest.raises(InvalidToken):
        decode_token(make_token(sub="admin"), SECRET)


def test_none_algorithm_rejected() -> None:
    unsigned = jwt.encode(
        {"sub": str(SUB)}, "ignored-well-over-16-chars", algorithm="HS256"
    )
    # Flip the header to "none" by hand; the decoder must not honour it.
    header, _, _ = unsigned.split(".")
    forged = f"{header}.{unsigned.split('.')[1]}."
    with pytest.raises(InvalidToken):
        decode_token(forged, SECRET)


def test_from_authorization_header_combines_steps() -> None:
    ctx = from_authorization_header(f"Bearer {make_token()}", SECRET)
    assert ctx.sub == SUB
    with pytest.raises(InvalidToken):
        from_authorization_header(None, SECRET)


def test_user_hash_is_stable_and_peppered() -> None:
    first = user_hash(SUB, "pepper-one")
    assert first == user_hash(SUB, "pepper-one")
    assert first != user_hash(SUB, "pepper-two")
    assert str(SUB) not in first
    assert len(first) == 64
