"""Digest state in Redis: who is opted in, when they last got a digest, and the
card waiting to be read.

Keys are prefixed `companion:` and never contain a raw user id: only the same
`user_hash` the rest of the service uses, so Redis cannot be turned into a user
directory.

Nothing here is authoritative: losing this state costs one extra digest, never
data. The platform database is never touched.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Final

from redis.exceptions import ResponseError

from app.companion.models import Digest

OPTIN_PREFIX: Final = "companion:optin:"
ENDED_PREFIX: Final = "companion:ended:"
LAST_RUN_PREFIX: Final = "companion:last:"
PENDING_PREFIX: Final = "companion:pending:"

CARD_TTL_SECONDS: Final = 36 * 60 * 60  # a digest older than 1.5 days is stale


@dataclass(frozen=True, slots=True)
class OptIn:
    user_hash: str
    enc_token: str
    expires_at: float

    def expired(self, now: float | None = None) -> bool:
        return (now or time.time()) >= self.expires_at


class DigestStore:
    def __init__(self, redis: Any) -> None:
        self._redis = redis

    # ---- opt-in (mirrors app/watch/main.py OptInStore) ----

    async def opt_in(self, user_hash: str, enc_token: str, ttl_seconds: int) -> None:
        await self._redis.set(
            f"{OPTIN_PREFIX}{user_hash}",
            json.dumps(
                {"enc_token": enc_token, "expires_at": time.time() + ttl_seconds}
            ),
            ex=ttl_seconds,
        )

    async def opt_out(self, user_hash: str) -> None:
        await self._redis.delete(f"{OPTIN_PREFIX}{user_hash}")
        await self._redis.delete(f"{PENDING_PREFIX}{user_hash}")
        await self._redis.delete(f"{ENDED_PREFIX}{user_hash}")

    async def optin_for(self, user_hash: str) -> OptIn | None:
        raw = await self._redis.get(f"{OPTIN_PREFIX}{user_hash}")
        if not raw:
            return None
        try:
            payload = json.loads(raw)
            return OptIn(
                user_hash=user_hash,
                enc_token=str(payload["enc_token"]),
                expires_at=float(payload["expires_at"]),
            )
        except (ValueError, KeyError, TypeError):
            return None

    async def opted_in(self) -> list[OptIn]:
        found: list[OptIn] = []
        async for key in self._redis.scan_iter(match=f"{OPTIN_PREFIX}*", count=100):
            text = key.decode() if isinstance(key, bytes) else key
            user_hash = text.removeprefix(OPTIN_PREFIX)
            optin = await self.optin_for(user_hash)
            if optin is not None and not optin.expired():
                found.append(optin)
        return found

    # ---- scheduling ----

    async def last_digest_at(self, user_hash: str) -> float | None:
        raw = await self._redis.get(f"{LAST_RUN_PREFIX}{user_hash}")
        try:
            return float(raw) if raw else None
        except (TypeError, ValueError):
            return None

    async def mark_digest_sent(self, user_hash: str, at: float | None = None) -> None:
        # Kept longer than the digest TTL so "once per day" cannot be reset by the
        # card expiring.
        await self._redis.set(
            f"{LAST_RUN_PREFIX}{user_hash}", str(at or time.time()), ex=7 * 24 * 3600
        )

    async def should_send(
        self, user_hash: str, *, min_interval_seconds: int, now: float | None = None
    ) -> bool:
        last = await self.last_digest_at(user_hash)
        if last is None:
            return True
        return (now or time.time()) - last >= min_interval_seconds

    # ---- delivery ----

    async def put_digest(self, user_hash: str, digest: Digest) -> None:
        await self._redis.set(
            f"{PENDING_PREFIX}{user_hash}",
            json.dumps(digest.to_dict()),
            ex=CARD_TTL_SECONDS,
        )

    async def take_digest(self, user_hash: str) -> dict[str, Any] | None:
        """Read the pending digest and consume it atomically.

        A GET-then-DEL would let two tabs (or a reload mid-render) both show the
        same digest and both mark it read, so the pop is atomic, with the same
        old-Redis fallback `app/agent/confirm.py` uses.
        """
        key = f"{PENDING_PREFIX}{user_hash}"
        raw: Any
        try:
            raw = await self._redis.getdel(key)
        except ResponseError as exc:
            if "unknown command" not in str(exc).lower():
                raise
            script = """
            local value = redis.call('GET', KEYS[1])
            if value then redis.call('DEL', KEYS[1]) end
            return value
            """
            raw = await self._redis.eval(script, 1, key)
        if not raw:
            return None
        text = raw.decode() if isinstance(raw, bytes) else raw
        try:
            value: dict[str, Any] = json.loads(text)
            return value
        except ValueError:
            return None

    # ---- honours "stop nudging me" ----

    async def stop(self, user_hash: str) -> None:
        """A student asked to stop receiving digests; kept separate from opt-out so
        the UI can offer "pause" without discarding the stored token."""
        await self._redis.set(f"{ENDED_PREFIX}{user_hash}", "1", ex=30 * 24 * 3600)

    async def stopped(self, user_hash: str) -> bool:
        return bool(await self._redis.get(f"{ENDED_PREFIX}{user_hash}"))
