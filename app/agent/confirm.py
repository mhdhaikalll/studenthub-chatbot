"""Pending write store and the approval gate (spec 8.4).

One pending write per session, in its own Redis key, so approval can claim it
with an atomic claim (`GETDEL`, or an equivalent script on old Redis): two
simultaneous Approves cannot both run, and a consumed approval cannot replay.

Refusals map to HTTP statuses at the route:
- pending belongs to another user  -> 403
- pending older than TTL, or gone  -> 409
- tool call id mismatch            -> 409 (the user approved a different proposal)
"""

from __future__ import annotations

import json
import secrets
import time
from dataclasses import dataclass
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import ResponseError

PENDING_TTL_SECONDS = 300  # "younger than 5 min" (spec 8.4 step 6)
KEY_PREFIX = "chat:pending:"


class PendingNotFound(Exception):
    """No pending write, expired, or already approved."""


class PendingMismatch(Exception):
    """The pending write exists but does not match the approval (id or user)."""


@dataclass(frozen=True, slots=True)
class PendingWrite:
    session_id: str
    tool_call_id: str
    user_hash: str
    tool: str
    args: dict[str, Any]
    human_summary: str
    created_at: float

    def is_stale(self, now: float | None = None) -> bool:
        return (now or time.time()) - self.created_at > PENDING_TTL_SECONDS


def new_tool_call_id() -> str:
    return "wc_" + secrets.token_urlsafe(16)


def _owner_key(session_id: str, tool_call_id: str) -> str:
    return f"{KEY_PREFIX}{session_id}:{tool_call_id}"


class PendingStore:
    def __init__(self, redis: Redis, ttl_seconds: int = PENDING_TTL_SECONDS) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    async def put(
        self,
        *,
        session_id: str,
        user_hash: str,
        tool: str,
        args: dict[str, Any],
        human_summary: str,
    ) -> PendingWrite:
        """Replace any pending write: one write per turn (spec 8.4)."""
        pending = PendingWrite(
            session_id=session_id,
            tool_call_id=new_tool_call_id(),
            user_hash=user_hash,
            tool=tool,
            args=args,
            human_summary=human_summary,
            created_at=time.time(),
        )
        await self.clear(session_id)
        await self._redis.set(
            _owner_key(session_id, pending.tool_call_id),
            json.dumps(
                {
                    "toolCallId": pending.tool_call_id,
                    "userHash": pending.user_hash,
                    "tool": pending.tool,
                    "args": pending.args,
                    "humanSummary": pending.human_summary,
                    "createdAt": pending.created_at,
                }
            ),
            ex=self._ttl,
        )
        return pending

    async def peek(self, session_id: str, tool_call_id: str) -> PendingWrite | None:
        raw = await self._redis.get(_owner_key(session_id, tool_call_id))
        return _decode(session_id, raw) if raw else None

    async def claim(
        self, *, session_id: str, tool_call_id: str, user_hash: str
    ) -> PendingWrite:
        """Atomically take the pending write. Exactly one caller can succeed.

        The atomic claim makes a double-approve a 409 by construction, not by
        timing. On a user mismatch the value is restored, so a stranger cannot
        delete someone else's pending approval as a side effect.
        """
        key = _owner_key(session_id, tool_call_id)
        raw = await self._claim_raw(key)
        if raw is None:
            raise PendingNotFound(session_id)
        pending = _decode(session_id, raw)
        if not secrets.compare_digest(pending.user_hash, user_hash):
            # Put it back untouched: the owner still needs to approve it.
            await self._redis.set(key, raw, ex=max(1, int(self._remaining(pending))))
            raise PendingMismatch("another user's pending write")
        if pending.is_stale():
            raise PendingNotFound("expired")
        return pending

    async def _claim_raw(self, key: str) -> str | None:
        """Remove and return the pending record atomically.

        GETDEL (Redis 6.2+) is a single command. On older servers the same
        guarantee comes from a one-shot Lua script: Redis runs scripts to
        completion without interleaving, so exactly one caller can pop the key.
        """
        try:
            value = await self._redis.getdel(key)
            return value.decode() if isinstance(value, bytes) else value
        except ResponseError as exc:
            # Only an unknown command means an older server; anything else (a
            # connection failure) must surface, not read as "nothing pending".
            if "unknown command" not in str(exc).lower():
                raise
            script = """
            local value = redis.call('GET', KEYS[1])
            if value then redis.call('DEL', KEYS[1]) end
            return value
            """
            # redis-py: eval(script, numkeys, *keys_and_args)
            popped = await self._redis.eval(script, 1, key)  # type: ignore[misc]
            if popped is None:
                return None
            return popped.decode() if isinstance(popped, bytes) else str(popped)

    async def clear(self, session_id: str) -> None:
        """Drop every pending write for a session (delete, or a new proposal)."""
        pattern = f"{KEY_PREFIX}{session_id}:*"
        async for key in self._redis.scan_iter(match=pattern, count=50):
            await self._redis.delete(key)

    @staticmethod
    def _remaining(pending: PendingWrite) -> float:
        return PENDING_TTL_SECONDS - (time.time() - pending.created_at)


def _decode(session_id: str, raw: str | bytes) -> PendingWrite:
    text = raw.decode() if isinstance(raw, bytes) else raw
    payload = json.loads(text)
    return PendingWrite(
        session_id=session_id,
        tool_call_id=payload["toolCallId"],
        user_hash=payload["userHash"],
        tool=payload["tool"],
        args=payload.get("args") or {},
        human_summary=payload.get("humanSummary") or "",
        created_at=float(payload["createdAt"]),
    )
