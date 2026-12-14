"""Batch runner: build a digest for every opted-in student, once a day.

Isolation is the whole point of this module:

- one student's failure never stops the pass,
- an unreadable token drops that opt-in instead of retrying forever,
- the cap is hard: a runaway opt-in list degrades to "some students wait a turn",
  never to "the worker never finishes",
- a student whose digest would be empty is skipped, so nobody is nudged daily to be
  told nothing happened.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from app.clients.personal import PersonalClient
from app.clients.studenthub import StudentHubClient
from app.companion.digest import generate
from app.companion.store import DigestStore, OptIn
from app.obs.logging import LOGGER

MIN_INTERVAL_SECONDS = 23 * 60 * 60  # "once a day" with slack for clock skew
DEFAULT_MAX_PER_PASS = 500


@dataclass
class PassReport:
    considered: int = 0
    sent: int = 0
    skipped_recent: int = 0
    skipped_empty: int = 0
    skipped_stopped: int = 0
    dropped_token: int = 0
    failed: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "considered": self.considered,
            "sent": self.sent,
            "skipped_recent": self.skipped_recent,
            "skipped_empty": self.skipped_empty,
            "skipped_stopped": self.skipped_stopped,
            "dropped_token": self.dropped_token,
            "failed": self.failed,
        }


class CompanionRunner:
    def __init__(
        self,
        *,
        store: DigestStore,
        client: StudentHubClient,
        decrypt: object,
        max_per_pass: int = DEFAULT_MAX_PER_PASS,
        min_interval_seconds: int = MIN_INTERVAL_SECONDS,
    ) -> None:
        self._store = store
        self._client = client
        self._decrypt = decrypt  # callable(blob) -> token; raises when unreadable
        self._max = max_per_pass
        self._interval = min_interval_seconds

    async def run_pass(self, *, now: float | None = None) -> PassReport:
        report = PassReport()
        optins = (await self._store.opted_in())[: self._max]
        for optin in optins:
            report.considered += 1
            await self._one(optin, report, now=now)
        LOGGER.info("digest_pass_finished", **report.as_dict())
        return report

    async def _one(
        self, optin: OptIn, report: PassReport, *, now: float | None
    ) -> None:
        if await self._store.stopped(optin.user_hash):
            report.skipped_stopped += 1
            return
        if not await self._store.should_send(
            optin.user_hash, min_interval_seconds=self._interval, now=now
        ):
            report.skipped_recent += 1
            return

        try:
            token = self._decrypt(optin.enc_token)  # type: ignore[operator]
        except Exception:
            # Drop the opt-in: the student must opt in again with a fresh token.
            await self._store.opt_out(optin.user_hash)
            report.dropped_token += 1
            return

        try:
            digest = await asyncio.wait_for(
                generate(PersonalClient(self._client), token), timeout=60
            )
        except TimeoutError:
            report.failed += 1
            pass
            LOGGER.warning("digest_timeout")
            return
        except Exception as exc:
            report.failed += 1
            pass
            LOGGER.warning("digest_failed", error_type=type(exc).__name__)
            return

        if digest.empty:
            # Nothing to say is not an error, and it is not worth a nudge. The
            # last-sent timestamp is still advanced so a quiet student is not
            # re-checked every pass.
            await self._store.mark_digest_sent(optin.user_hash, now)
            report.skipped_empty += 1
            return

        await self._store.put_digest(optin.user_hash, digest)
        await self._store.mark_digest_sent(optin.user_hash, now)
        report.sent += 1


async def run_forever(runner: CompanionRunner, *, interval_seconds: int = 3600) -> None:
    """Hourly check; the per-student interval is what actually paces digests."""
    while True:
        try:
            await runner.run_pass()
        except Exception as exc:
            LOGGER.error("digest_pass_crashed", error_type=type(exc).__name__)
        await asyncio.sleep(max(60, interval_seconds))
