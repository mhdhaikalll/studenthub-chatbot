"""Session store: Redis `chat:session:{id}`, 30 min idle TTL, last 20 turns (§8.3).

Losing Redis loses conversations, not platform data. The store holds no raw user
id: ownership is checked against `user_hash`, and no token is stored in P1 because
nothing is written (P4 adds `enc_token`).
"""

from __future__ import annotations

import json
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Final

from redis.asyncio import Redis

MAX_TURNS: Final = 20
KEY_PREFIX: Final = "chat:session:"


class SessionNotFound(Exception):
    """No session, or it expired."""


class SessionForbidden(Exception):
    """The session belongs to another user."""


@dataclass
class PendingWrite:
    tool_call_id: str
    name: str
    args: dict[str, Any]
    user_hash: str
    created_at: float


@dataclass
class Session:
    session_id: str
    user_hash: str
    turns: list[dict[str, Any]] = field(default_factory=list)
    pending: PendingWrite | None = None
    enc_token: str | None = None
    created_at: float = field(default_factory=time.time)
    caller: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(
            {
                "user_hash": self.user_hash,
                "created_at": self.created_at,
                "turns": self.turns,
                "pending": None
                if self.pending is None
                else {
                    "toolCallId": self.pending.tool_call_id,
                    "name": self.pending.name,
                    "args": self.pending.args,
                    "user_hash": self.pending.user_hash,
                    "created_at": self.pending.created_at,
                },
                "enc_token": self.enc_token,
                "caller": self.caller,
            }
        )

    @classmethod
    def from_json(cls, session_id: str, raw: str) -> Session:
        payload = json.loads(raw)
        pending_raw = payload.get("pending")
        pending = (
            PendingWrite(
                tool_call_id=pending_raw["toolCallId"],
                name=pending_raw["name"],
                args=pending_raw.get("args") or {},
                user_hash=pending_raw["user_hash"],
                created_at=float(pending_raw["created_at"]),
            )
            if pending_raw
            else None
        )
        return cls(
            session_id=session_id,
            user_hash=payload["user_hash"],
            turns=list(payload.get("turns") or []),
            pending=pending,
            enc_token=payload.get("enc_token"),
            created_at=float(payload.get("created_at") or time.time()),
            caller=dict(payload.get("caller") or {}),
        )

    def append_turn(self, role: str, text: str, **extra: Any) -> None:
        turn: dict[str, Any] = {"role": role, "text": text}
        turn.update(extra)
        self.turns.append(turn)
        # Keep the newest MAX_TURNS; older turns are dropped, never summarised.
        self.turns = self.turns[-MAX_TURNS:]

    def history(self) -> list[dict[str, Any]]:
        return list(self.turns)


class SessionStore:
    def __init__(self, redis: Redis, ttl_seconds: int = 1800) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    @staticmethod
    def new_id() -> str:
        return secrets.token_urlsafe(18)

    async def create(self, user_hash: str, session_id: str | None = None) -> Session:
        session = Session(session_id=session_id or self.new_id(), user_hash=user_hash)
        await self.save(session)
        return session

    async def get(self, session_id: str, user_hash: str) -> Session:
        raw = await self._redis.get(f"{KEY_PREFIX}{session_id}")
        if raw is None:
            raise SessionNotFound(session_id)
        session = Session.from_json(session_id, raw)
        if not secrets.compare_digest(session.user_hash, user_hash):
            raise SessionForbidden(session_id)
        return session

    async def get_or_create(self, session_id: str | None, user_hash: str) -> Session:
        if not session_id:
            return await self.create(user_hash)
        try:
            return await self.get(session_id, user_hash)
        except SessionNotFound:
            # A stale id from a reloaded browser is not an error: start fresh.
            return await self.create(user_hash, session_id=session_id)

    async def save(self, session: Session) -> None:
        await self._redis.set(
            f"{KEY_PREFIX}{session.session_id}",
            session.to_json(),
            ex=self._ttl,
        )

    async def delete(self, session_id: str, user_hash: str) -> bool:
        session = await self.get(session_id, user_hash)  # raises 403/404 first
        deleted: int = await self._redis.delete(f"{KEY_PREFIX}{session.session_id}")
        return deleted > 0
