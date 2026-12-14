"""Optional proactive watch process (spec 9.4). Off unless opted in.

Opens one Socket.IO connection per opted-in user to `/notifications` with that
user's own token and turns `notification:new` into a queued proactive card.

Non-negotiables, because this process holds user tokens:

- One socket per user, hard cap `WATCH_MAX_CONNECTIONS`; a second opt-in for the
  same user is a no-op, never a second socket.
- Close on `auth:expired`, and never reconnect with a stale token: the server
  revalidates `ver` every 5 minutes, so a revoked session ends the socket too.
- Never log a handshake payload, a token, or a notification body. Cards are
  metadata only (type, title length, time) plus a reference id.
- Proactive is a convenience: if this process dies, the UI still pulls on the next
  message. Nothing here is on the chat path.

The registry of opted-in users lives in Redis (`watch:optin:<hash>`) so the web
process can opt a user in and this worker can pick it up; the token itself is
stored encrypted (`auth/crypto.py`) and decrypted only to open the socket.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Final

OPTIN_PREFIX: Final = "watch:optin:"
CARD_TTL_SECONDS: Final = 3600
MAX_TITLE_CHARS: Final = 160


@dataclass(frozen=True, slots=True)
class OptIn:
    user_hash: str
    enc_token: str
    expires_at: float

    def expired(self, now: float | None = None) -> bool:
        return (now or time.time()) >= self.expires_at


@dataclass
class ProactiveCard:
    """What the UI shows. Metadata only: never the notification body."""

    type: str
    title: str
    reference_id: str | None
    created_at: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(
            {
                "type": self.type,
                "title": self.title[:MAX_TITLE_CHARS],
                "referenceId": self.reference_id,
                "createdAt": self.created_at,
            }
        )


def card_from_notification(payload: Any) -> ProactiveCard | None:
    """Build a card from a `notification:new` payload, or None if unusable.

    Unknown or malformed payloads are dropped rather than guessed at: a wrong card
    is worse than a missing one, and the UI pulls the real list on next message.
    """
    if not isinstance(payload, dict):
        return None
    notification_type = payload.get("type")
    title = payload.get("title")
    if not isinstance(notification_type, str) or not notification_type:
        return None
    if not isinstance(title, str) or not title.strip():
        return None
    reference = payload.get("referenceId")
    return ProactiveCard(
        type=notification_type,
        # Bounded at construction, not only when serialised: nothing downstream
        # should ever hold an unbounded upstream string.
        title=title.strip()[:MAX_TITLE_CHARS],
        reference_id=reference if isinstance(reference, str) else None,
    )


class OptInStore:
    def __init__(self, redis: Any) -> None:
        self._redis = redis

    async def add(self, user_hash: str, enc_token: str, ttl_seconds: int) -> None:
        await self._redis.set(
            f"{OPTIN_PREFIX}{user_hash}",
            json.dumps(
                {"enc_token": enc_token, "expires_at": time.time() + ttl_seconds}
            ),
            ex=ttl_seconds,
        )

    async def remove(self, user_hash: str) -> None:
        await self._redis.delete(f"{OPTIN_PREFIX}{user_hash}")

    async def get(self, user_hash: str) -> OptIn | None:
        raw = await self._redis.get(f"{OPTIN_PREFIX}{user_hash}")
        return _decode_optin(user_hash, raw) if raw else None

    async def all(self) -> list[OptIn]:
        found: list[OptIn] = []
        async for key in self._redis.scan_iter(match=f"{OPTIN_PREFIX}*", count=100):
            text = key.decode() if isinstance(key, bytes) else key
            raw = await self._redis.get(text)
            optin = _decode_optin(text.removeprefix(OPTIN_PREFIX), raw) if raw else None
            if optin is not None and not optin.expired():
                found.append(optin)
        return found


def _decode_optin(user_hash: str, raw: str | bytes) -> OptIn | None:
    try:
        payload = json.loads(raw)
        return OptIn(
            user_hash=user_hash,
            enc_token=str(payload["enc_token"]),
            expires_at=float(payload["expires_at"]),
        )
    except (ValueError, KeyError, TypeError):
        return None


class WatchWorker:
    """Owns one socket per opted-in user, up to a hard cap.

    The `connect` callable is injected so tests exercise the lifecycle without a
    real Socket.IO server: `(url, token, on_notification, on_expired) -> handle`.
    """

    def __init__(
        self,
        *,
        base_url: str,
        max_connections: int,
        queue_user: Any,
        connector: Any = None,
    ) -> None:
        self._base_url = base_url
        self._max = max_connections
        self._queue_user = queue_user
        self._connector = connector or _open_socket
        self._sockets: dict[str, Any] = {}
        self.refused = 0

    @property
    def count(self) -> int:
        return len(self._sockets)

    def has(self, user_hash: str) -> bool:
        return user_hash in self._sockets

    async def ensure(self, optin: OptIn, token: str) -> bool:
        """Open a socket for this user unless one exists or the cap is reached."""
        if optin.user_hash in self._sockets:
            return True  # one socket per user, never two
        if len(self._sockets) >= self._max:
            self.refused += 1
            return False
        handle = await self._connect(
            user_hash=optin.user_hash,
            token=token,
        )
        self._sockets[optin.user_hash] = handle
        return True

    async def _connect(self, *, user_hash: str, token: str) -> Any:
        return await self._connector(
            base_url=self._base_url,
            token=token,
            on_notification=lambda payload: self._on_notification(user_hash, payload),
            on_expired=lambda: self._on_expired(user_hash),
        )

    async def _on_notification(self, user_hash: str, payload: Any) -> None:
        card = card_from_notification(payload)
        if card is None:
            return
        # Queue only: this worker never calls the LLM, so a notification cannot
        # become a chat turn the user did not ask for.
        await self._queue_user(user_hash, card)

    async def _on_expired(self, user_hash: str) -> None:
        """The server rejected the session: drop the socket and never retry."""
        handle = self._sockets.pop(user_hash, None)
        if handle is not None:
            await _close_handle(handle)

    async def close_all(self) -> None:
        for handle in list(self._sockets.values()):
            await _close_handle(handle)
        self._sockets.clear()


async def _open_socket(
    *,
    base_url: str,
    token: str,
    on_notification: Any,
    on_expired: Any,
) -> Any:
    """Real Socket.IO connection. Degrades to a no-op if the client is absent."""
    try:
        import socketio
    except ImportError:  # optional dependency, only needed for the watch profile
        raise RuntimeError(
            "python-socketio is not installed; watch is unavailable"
        ) from None

    client = socketio.AsyncClient(reconnection=True, reconnection_attempts=3)

    @client.on("notification:new", namespace="/notifications")  # type: ignore[misc]
    async def _new(payload: Any) -> None:
        await on_notification(payload)

    @client.on("auth:expired", namespace="/notifications")  # type: ignore[misc]
    async def _expired() -> None:
        # Disconnect first: reconnect after `auth:expired` would retry a dead token.
        await client.disconnect()
        await on_expired()

    try:
        await client.connect(
            base_url,
            namespaces=["/notifications"],
            auth={"token": token},
            transports=["websocket"],
            wait_timeout=10,
        )
    except Exception:
        # A failed connect leaves an aiohttp session open; over many retries that
        # is a leak, so tear it down before re-raising.
        await _close_handle(client)
        raise
    return client


async def _close_handle(handle: Any) -> None:
    try:
        await handle.disconnect()
    except Exception:
        return


async def main() -> int:
    """`python -m app.watch.main`. Exits non-zero if watch is not enabled."""
    from redis.asyncio import Redis

    from app.auth.crypto import TokenCipher
    from app.obs.logging import LOGGER, configure_logging
    from app.settings import get_settings

    settings = get_settings()
    configure_logging(settings.log_level)
    if settings.watch_max_connections <= 0:
        LOGGER.info("watch_disabled", reason="WATCH_MAX_CONNECTIONS is 0")
        return 0

    redis = Redis.from_url(settings.redis_url.get_secret_value(), decode_responses=True)
    store = OptInStore(redis)
    cipher = TokenCipher.from_base64(settings.session_key.get_secret_value())

    async def queue_user(user_hash: str, card: ProactiveCard) -> None:
        # Queued for the UI to pick up; never sent as a chat turn.
        await redis.set(f"watch:queue:{user_hash}", card.to_json(), ex=CARD_TTL_SECONDS)
        LOGGER.info("watch_card_queued", type=card.type)

    worker = WatchWorker(
        base_url=settings.api_base_url,
        max_connections=settings.watch_max_connections,
        queue_user=queue_user,
    )
    LOGGER.info("watch_started", cap=settings.watch_max_connections)
    try:
        while True:
            for optin in await store.all():
                if optin.expired():
                    await store.remove(optin.user_hash)
                    continue
                try:
                    token = cipher.decrypt(optin.enc_token)
                except Exception:
                    await store.remove(optin.user_hash)
                    continue
                await worker.ensure(optin, token)
            await asyncio.sleep(15)
    finally:
        await worker.close_all()
        await redis.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
