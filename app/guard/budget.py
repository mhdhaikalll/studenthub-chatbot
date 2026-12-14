"""Per-user turn budgets and the single-turn lock (spec §8.2, §11).

Fail closed (AGENTS.md §2.10): any Redis failure rejects the turn. A budget that
silently allows traffic when Redis is down is not a budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final

from redis.asyncio import Redis

MINUTE_TTL_MS: Final = 61_000
DAY_TTL_MS: Final = 86_461_000
LOCK_TTL_MS: Final = 35_000


class RejectReason(str, Enum):
    LIMIT_MINUTE = "limit_minute"
    LIMIT_DAY = "limit_day"
    CONCURRENT_TURN = "concurrent_turn"
    STORE_UNAVAILABLE = "store_unavailable"


@dataclass(frozen=True, slots=True)
class BudgetDecision:
    allowed: bool
    reason: RejectReason | None = None
    retry_after: int | None = None

    @property
    def user_message(self) -> str:
        if self.reason is RejectReason.LIMIT_DAY:
            return "You have reached today's chat limit. Try again tomorrow."
        if self.reason is RejectReason.CONCURRENT_TURN:
            return "Your previous message is still being answered."
        return "That is too many messages right now. Try again in a minute."


_ALLOWED = BudgetDecision(True)


class BudgetGuard:
    def __init__(
        self,
        redis: Redis,
        *,
        per_minute: int,
        per_day: int,
    ) -> None:
        self._redis = redis
        self._minute = per_minute
        self._day = per_day

    async def check_and_acquire(self, user_hash: str, turn_id: str) -> BudgetDecision:
        """Counters first, then the lock; both must succeed or the turn is refused."""
        minute_key = f"chat:budget:{user_hash}:min"
        day_key = f"chat:budget:{user_hash}:day"
        lock_key = f"chat:lock:{user_hash}"
        try:
            minute_count = await self._incr_with_ttl(minute_key, MINUTE_TTL_MS)
            day_count = await self._incr_with_ttl(day_key, DAY_TTL_MS)
            if minute_count > self._minute:
                return BudgetDecision(False, RejectReason.LIMIT_MINUTE, retry_after=60)
            if day_count > self._day:
                return BudgetDecision(False, RejectReason.LIMIT_DAY, retry_after=None)
            acquired = await self._redis.set(lock_key, turn_id, nx=True, px=LOCK_TTL_MS)
            if not acquired:
                return BudgetDecision(
                    False, RejectReason.CONCURRENT_TURN, retry_after=5
                )
        except Exception:
            return BudgetDecision(False, RejectReason.STORE_UNAVAILABLE, retry_after=30)
        return _ALLOWED

    async def release(self, user_hash: str, turn_id: str) -> None:
        """Release only our own lock, so a stale turn cannot free a newer one."""
        lock_key = f"chat:lock:{user_hash}"
        script = """
        if redis.call('get', KEYS[1]) == ARGV[1] then
            return redis.call('del', KEYS[1])
        end
        return 0
        """
        try:
            await self._redis.eval(script, 1, lock_key, turn_id)  # type: ignore[misc]
        except Exception:
            return

    async def _incr_with_ttl(self, key: str, ttl_ms: int) -> int:
        script = """
        local count = redis.call('INCR', KEYS[1])
        if count == 1 then
            redis.call('PEXPIRE', KEYS[1], ARGV[1])
        end
        return count
        """
        value: int = await self._redis.eval(script, 1, key, str(ttl_ms))  # type: ignore[misc]
        return int(value)
