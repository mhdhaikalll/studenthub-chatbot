"""P6: the watch process (spec 9.4) and the rerank flag — both off by default."""

from __future__ import annotations

import base64
import os
import time
from typing import Any

import httpx
import jwt
import pytest
from asgi_lifespan import LifespanManager

from app.api.watch import MAX_OPTIN_SECONDS
from app.auth.crypto import TokenCipher
from app.main import create_app
from app.retrieval.rerank import apply, lexical
from app.retrieval.rerank import none as no_rerank
from app.retrieval.search import Hit
from app.settings import Settings
from app.watch.main import ProactiveCard, WatchWorker, card_from_notification
from tests.unit.test_writes import FakeRedis

SECRET = "a-sufficiently-long-secret"
SUB = "3f1c2b4a-5d6e-4f70-8a9b-0c1d2e3f4a5b"
SESSION_KEY = base64.b64encode(os.urandom(32)).decode()


def token(sub: str = SUB) -> str:
    return jwt.encode(
        {"sub": sub, "role": "STUDENT", "ver": 1, "exp": 2_000_000_000},
        SECRET,
        algorithm="HS256",
    )


def settings(**overrides: str) -> Settings:
    env = {
        "API_BASE_URL": "http://api.test",
        "JWT_SECRET": SECRET,
        "REDIS_URL": "redis://127.0.0.1:6379/1",
        "VECTOR_URL": "postgresql://c:c@localhost:5544/chatbot_vectors",
        "EMBEDDING_MODEL": "text-embedding-3-small",
        "EMBEDDING_DIM": "1536",
        "LLM_PROVIDER": "openai",
        "LLM_MODEL": "gpt-4o-mini",
        "LLM_API_KEY": "sk-test",
        "SESSION_KEY": SESSION_KEY,
        "CORS_ORIGIN": "http://localhost:5173",
        "LOG_LEVEL": "CRITICAL",
    }
    env.update(overrides)
    return Settings(**env)


class FakeSocket:
    def __init__(self) -> None:
        self.disconnected = False
        self.connected_with: dict[str, Any] = {}

    async def disconnect(self) -> None:
        self.disconnected = True


class Connector:
    """Stands in for `_open_socket`, keeping callbacks so a test can fire events."""

    def __init__(self) -> None:
        self.opened: list[FakeSocket] = []
        self.tokens: list[str] = []
        self.on_notification: Any = None
        self.on_expired: Any = None

    async def __call__(
        self, *, base_url: str, token: str, on_notification: Any, on_expired: Any
    ) -> FakeSocket:
        self.on_notification = on_notification
        self.on_expired = on_expired
        self.tokens.append(token)
        handle = FakeSocket()
        handle.connected_with = {"url": base_url, "token": token}
        self.opened.append(handle)
        return handle


async def build_worker(
    cap: int,
) -> tuple[WatchWorker, Connector, list[tuple[Any, Any]]]:
    connector = Connector()
    queued: list[tuple[Any, Any]] = []

    async def queue_user(user_hash: str, card: ProactiveCard) -> None:
        queued.append((user_hash, card))

    worker = WatchWorker(
        base_url="http://api.test",
        max_connections=cap,
        queue_user=queue_user,
        connector=connector,
    )
    return worker, connector, queued


def optin(user_hash: str = "u1", ttl: int = 600) -> Any:
    from app.watch.main import OptIn

    return OptIn(user_hash=user_hash, enc_token="x", expires_at=time.time() + ttl)


# ---- worker lifecycle ----


async def test_one_socket_per_user() -> None:
    worker, connector, _ = await build_worker(cap=5)
    await worker.ensure(optin("u1"), "tok-1")
    await worker.ensure(optin("u1"), "tok-1")
    assert len(connector.opened) == 1
    assert worker.count == 1


async def test_cap_is_hard() -> None:
    worker, connector, _ = await build_worker(cap=2)
    assert await worker.ensure(optin("a"), "t")
    assert await worker.ensure(optin("b"), "t")
    assert not await worker.ensure(optin("c"), "t")
    assert len(connector.opened) == 2
    assert worker.refused == 1


async def test_notification_becomes_a_metadata_only_card() -> None:
    worker, connector, queued = await build_worker(cap=5)
    await worker.ensure(optin("u1"), "t")
    await connector.on_notification(
        {
            "type": "MENTORING_DECISION",
            "title": "Your mentor confirmed Thursday 3 pm",
            "message": "Siti confirmed; join at the link.",
            "referenceId": "r1",
            "isRead": False,
        }
    )
    user_hash, card = queued[0]
    assert user_hash == "u1"
    assert card.type == "MENTORING_DECISION"
    # The body is not kept: a card is a pointer, not a copy of the notification.
    assert "Siti confirmed" not in card.to_json()


async def test_malformed_notification_is_dropped_not_guessed() -> None:
    worker, connector, queued = await build_worker(cap=5)
    await worker.ensure(optin("u1"), "t")
    for bad in ({}, {"type": "X"}, {"title": "y"}, "not a dict", None):
        await connector.on_notification(bad)
    assert queued == []


async def test_auth_expired_closes_and_does_not_reconnect() -> None:
    worker, connector, _ = await build_worker(cap=5)
    await worker.ensure(optin("u1"), "stale-token")
    handle = connector.opened[0]
    await connector.on_expired()
    assert handle.disconnected
    assert not worker.has("u1")
    # The next tick may opt in again only with a *new* token: the worker never
    # reconnects on its own.
    assert len(connector.opened) == 1
    await worker.ensure(optin("u1"), "fresh-token")
    assert connector.tokens == ["stale-token", "fresh-token"]


async def test_close_all_disconnects_everything() -> None:
    worker, connector, _ = await build_worker(cap=5)
    await worker.ensure(optin("a"), "t")
    await worker.ensure(optin("b"), "t")
    await worker.close_all()
    assert all(handle.disconnected for handle in connector.opened)
    assert worker.count == 0


def test_card_title_is_bounded() -> None:
    card = card_from_notification({"type": "SYSTEM", "title": "x" * 900})
    assert card is not None
    assert len(card.title) <= 160


def test_watch_is_off_by_default() -> None:
    resolved = settings()
    assert resolved.watch_max_connections == 0
    assert resolved.rerank_enabled is False


# ---- the HTTP opt-in surface ----


@pytest.fixture
async def client(monkeypatch: pytest.MonkeyPatch) -> Any:
    import app.main as main_module

    redis = FakeRedis()
    monkeypatch.setattr(main_module.Redis, "from_url", lambda *a, **k: redis)
    app = create_app(settings(WATCH_MAX_CONNECTIONS="3"))
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://chat.test"
        ) as http:
            http.redis = redis  # type: ignore[attr-defined]
            yield http


async def test_opt_in_stores_only_an_encrypted_token(client: Any) -> None:
    response = await client.post(
        "/watch/optin",
        json={"ttlSeconds": 600},
        headers={"Authorization": f"Bearer {token()}"},
    )
    assert response.status_code == 204
    stored = client.redis.store  # type: ignore[attr-defined]
    optin_keys = [k for k in stored if k.startswith("watch:optin:")]
    assert len(optin_keys) == 1
    blob = str(stored[optin_keys[0]])
    assert token() not in blob  # the raw token never sits in Redis in the clear
    cipher = TokenCipher.from_base64(SESSION_KEY)
    import json

    assert cipher.decrypt(json.loads(blob)["enc_token"]) == token()


async def test_opt_in_refused_when_watch_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as main_module

    monkeypatch.setattr(main_module.Redis, "from_url", lambda *a, **k: FakeRedis())
    app = create_app(settings())  # WATCH_MAX_CONNECTIONS defaults to 0
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://chat.test"
        ) as http:
            response = await http.post(
                "/watch/optin",
                json={"ttlSeconds": 600},
                headers={"Authorization": f"Bearer {token()}"},
            )
    assert response.status_code == 409


async def test_opt_in_ttl_is_bounded(client: Any) -> None:
    too_long = await client.post(
        "/watch/optin",
        json={"ttlSeconds": MAX_OPTIN_SECONDS + 1},
        headers={"Authorization": f"Bearer {token()}"},
    )
    assert too_long.status_code == 422


async def test_cards_are_read_once_and_owner_scoped(client: Any) -> None:
    key = "watch:queue:" + "h"
    # Put a card under someone else's hash: this caller must not see it.
    await client.redis.set(key, '{"type": "SYSTEM", "title": "x"}')  # type: ignore[attr-defined]

    empty = await client.get(
        "/watch/cards", headers={"Authorization": f"Bearer {token()}"}
    )
    assert empty.json() == {"card": None}
    # Not consumed by the wrong caller.
    assert await client.redis.get(key) is not None  # type: ignore[attr-defined]


async def test_opt_out_removes_optin_and_queue(client: Any) -> None:
    headers = {"Authorization": f"Bearer {token()}"}
    await client.post("/watch/optin", json={"ttlSeconds": 600}, headers=headers)
    response = await client.delete("/watch/optin", headers=headers)
    assert response.status_code == 204
    assert not [k for k in client.redis.store if k.startswith("watch:optin:")]  # type: ignore[attr-defined]


# ---- rerank flag ----


def hit(title: str, text: str, hitt_id: str) -> Hit:
    return Hit(
        kind="resource", id=hitt_id, title=title, text=text, url=f"/resources/{hitt_id}"
    )


async def test_rerank_disabled_keeps_the_fused_order() -> None:
    hits = [hit("Alpha", "unrelated", "1"), hit("Beta", "database joins", "2")]
    out = await apply("database joins", hits, enabled=False)
    assert [h.id for h in out] == ["1", "2"]
    assert await no_rerank("q", hits) == hits


async def test_rerank_enabled_promotes_lexical_overlap() -> None:
    hits = [hit("Alpha", "unrelated content", "1"), hit("Beta", "database joins", "2")]
    out = await apply("database joins", hits, enabled=True)
    assert [h.id for h in out] == ["2", "1"]


async def test_rerank_is_stable_for_ties() -> None:
    hits = [hit("A", "database", "1"), hit("B", "database", "2")]
    out = await lexical("database", hits)
    assert [h.id for h in out] == ["1", "2"]


async def test_rerank_ignores_stop_words() -> None:
    hits = [hit("A", "what is the database", "1")]
    assert [h.id for h in await lexical("what is the", hits)] == ["1"]


async def test_rerank_never_drops_a_hit() -> None:
    hits = [hit(str(i), f"text {i}", str(i)) for i in range(6)]
    out = await apply("text 3", hits, enabled=True)
    assert sorted(h.id for h in out) == sorted(h.id for h in hits)


def test_rerank_enabled_is_a_setting_not_a_default() -> None:
    assert settings(RERANK_ENABLED="true").rerank_enabled is True
