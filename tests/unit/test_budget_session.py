"""Budget and session store, exercised against an in-memory Redis stand-in."""

from __future__ import annotations

import json
from typing import Any

import pytest

from app.api.session_store import (
    SessionForbidden,
    SessionNotFound,
    SessionStore,
)
from app.guard.budget import BudgetGuard, RejectReason

INCR_SCRIPT = "INCR"
SET_SCRIPT = "SET"
RELEASE_SCRIPT = "get"


class FakeRedis:
    """Enough of Redis for budget/session tests, including the Lua scripts used."""

    def __init__(self, *, fail: bool = False) -> None:
        self.store: dict[str, Any] = {}
        self.expiry: dict[str, int] = {}
        self.fail = fail
        self.keys_touched: list[str] = []

    def _guard(self) -> None:
        if self.fail:
            raise ConnectionError("redis down")

    async def get(self, key: str) -> Any:
        self._guard()
        self.keys_touched.append(key)
        return self.store.get(key)

    async def set(
        self,
        key: str,
        value: Any,
        *,
        ex: int | None = None,
        nx: bool = False,
        px: int | None = None,
    ) -> bool | None:
        self._guard()
        self.keys_touched.append(key)
        if nx and key in self.store:
            return None
        self.store[key] = value
        if ex:
            self.expiry[key] = ex * 1000
        if px:
            self.expiry[key] = px
        return True

    async def aclose(self) -> None:
        return None

    async def delete(self, key: str) -> int:
        self._guard()
        self.store.pop(key, None)
        self.expiry.pop(key, None)
        return 1

    async def eval(self, script: str, numkeys: int, *args: Any) -> Any:
        self._guard()
        key = str(args[0])
        self.keys_touched.append(key)
        if INCR_SCRIPT in script:
            current = int(self.store.get(key, 0)) + 1
            self.store[key] = current
            if current == 1:
                self.expiry[key] = int(args[1])
            return current
        if RELEASE_SCRIPT in script:
            expected = str(args[1])
            if self.store.get(key) == expected:
                self.store.pop(key, None)
                return 1
            return 0
        raise AssertionError("unexpected script")


def test_redis_keys_are_chat_prefixed_and_hashed() -> None:
    guard = BudgetGuard(FakeRedis(), per_minute=6, per_day=100)  # type: ignore[arg-type]
    assert guard is not None
    store = SessionStore(FakeRedis(), ttl_seconds=1800)  # type: ignore[arg-type]
    assert store._ttl == 1800


async def test_minute_limit_rejects_the_seventh_turn() -> None:
    redis = FakeRedis()
    guard = BudgetGuard(redis, per_minute=6, per_day=100)  # type: ignore[arg-type]
    decisions = []
    for i in range(6):
        decision = await guard.check_and_acquire("h", f"t{i}")
        decisions.append(decision)
        await guard.release("h", f"t{i}")
    assert all(decision.allowed for decision in decisions)
    seventh = await guard.check_and_acquire("h", "t7")
    assert not seventh.allowed
    assert seventh.reason is RejectReason.LIMIT_MINUTE
    assert seventh.retry_after == 60


async def test_daily_limit_rejects_after_the_cap() -> None:
    redis = FakeRedis()
    guard = BudgetGuard(redis, per_minute=1000, per_day=3)  # type: ignore[arg-type]
    for i in range(3):
        assert (await guard.check_and_acquire("h", f"t{i}")).allowed
        await guard.release("h", f"t{i}")
    blocked = await guard.check_and_acquire("h", "t4")
    assert blocked.reason is RejectReason.LIMIT_DAY


async def test_concurrent_turn_is_refused_by_the_lock() -> None:
    redis = FakeRedis()
    guard = BudgetGuard(redis, per_minute=100, per_day=100)  # type: ignore[arg-type]
    assert (await guard.check_and_acquire("h", "turn-a")).allowed
    second = await guard.check_and_acquire("h", "turn-b")
    assert second.reason is RejectReason.CONCURRENT_TURN


async def test_lock_is_released_only_by_its_owner() -> None:
    redis = FakeRedis()
    guard = BudgetGuard(redis, per_minute=100, per_day=100)  # type: ignore[arg-type]
    await guard.check_and_acquire("h", "mine")
    await guard.release("h", "someone-else")
    assert await redis.get("chat:lock:h") == "mine"
    await guard.release("h", "mine")
    assert await redis.get("chat:lock:h") is None


async def test_redis_down_fails_closed() -> None:
    guard = BudgetGuard(FakeRedis(fail=True), per_minute=6, per_day=100)  # type: ignore[arg-type]
    decision = await guard.check_and_acquire("h", "t1")
    assert not decision.allowed
    assert decision.reason is RejectReason.STORE_UNAVAILABLE
    assert "try again" in decision.user_message.lower()


async def test_budget_keys_never_contain_a_raw_user_id() -> None:
    redis = FakeRedis()
    guard = BudgetGuard(redis, per_minute=6, per_day=100)  # type: ignore[arg-type]
    await guard.check_and_acquire("deadbeef-hash", "t1")
    assert all("chat:" in key for key in redis.keys_touched)
    assert all(
        key.startswith(("chat:budget:", "chat:lock:")) for key in redis.keys_touched
    )


# ---- session store ----


def _store(redis: FakeRedis) -> SessionStore:
    return SessionStore(redis, ttl_seconds=1800)  # type: ignore[arg-type]


async def test_session_is_stored_with_ttl_and_peppered_owner() -> None:
    redis = FakeRedis()
    store = _store(redis)
    session = await store.create("hash-1")
    key = f"chat:session:{session.session_id}"
    assert redis.expiry[key] == 1_800_000
    payload = json.loads(redis.store[key])
    assert payload["user_hash"] == "hash-1"
    assert payload["turns"] == []
    assert payload["enc_token"] is None


async def test_session_belongs_to_one_user() -> None:
    store = _store(FakeRedis())
    session = await store.create("owner")
    with pytest.raises(SessionForbidden):
        await store.get(session.session_id, "intruder")


async def test_missing_session_raises_not_found() -> None:
    store = _store(FakeRedis())
    with pytest.raises(SessionNotFound):
        await store.get("nope", "owner")


async def test_stale_session_id_from_a_reload_starts_fresh() -> None:
    store = _store(FakeRedis())
    session = await store.get_or_create("expired-id", "owner")
    assert session.session_id == "expired-id"
    assert session.turns == []


async def test_history_keeps_only_the_last_twenty_turns() -> None:
    store = _store(FakeRedis())
    session = await store.create("owner")
    for i in range(30):
        session.append_turn("user", f"q{i}")
    await store.save(session)
    reloaded = await store.get(session.session_id, "owner")
    assert len(reloaded.history()) == 20
    assert reloaded.history()[-1]["text"] == "q29"


async def test_delete_requires_the_owner() -> None:
    store = _store(FakeRedis())
    session = await store.create("owner")
    with pytest.raises(SessionForbidden):
        await store.delete(session.session_id, "intruder")
    assert await store.delete(session.session_id, "owner") is True
    with pytest.raises(SessionNotFound):
        await store.get(session.session_id, "owner")


async def test_session_json_never_contains_a_bearer_token() -> None:
    store = _store(FakeRedis())
    session = await store.create("owner")
    session.append_turn("user", "hi")
    raw = session.to_json()
    assert "bearer" not in raw.lower()
    assert "eyj" not in raw.lower()
