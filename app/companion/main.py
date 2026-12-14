"""`python -m app.companion.main [--once]` — the digest scheduler (Option A).

Runs inside the service, like `app/watch/main.py`: no cron dependency, a hard cap
per pass, isolation per student. `--once` performs a single pass and exits, which
CI and the operator smoke test use.

The token comes from the opt-in store (encrypted, written by
`POST /companion/optin`), so this process can act for a student only because that
student opted in.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from collections.abc import AsyncIterator
from typing import Any

import httpx
from redis.asyncio import Redis


@contextlib.asynccontextmanager
async def _runner(max_per_pass: int | None = None) -> AsyncIterator[Any]:
    """Build a runner with everything it needs, and tear it all down again."""
    from app.auth.crypto import TokenCipher
    from app.clients.studenthub import StudentHubClient
    from app.companion.runner import DEFAULT_MAX_PER_PASS, CompanionRunner
    from app.companion.store import DigestStore
    from app.settings import get_settings

    settings = get_settings()
    redis = Redis.from_url(settings.redis_url.get_secret_value(), decode_responses=True)
    cipher = TokenCipher.from_base64(settings.session_key.get_secret_value())
    try:
        async with httpx.AsyncClient(timeout=settings.upstream_timeout_seconds) as http:
            yield CompanionRunner(
                store=DigestStore(redis),
                client=StudentHubClient(
                    http, settings.api_base_url, settings.upstream_timeout_seconds
                ),
                decrypt=cipher.decrypt,
                max_per_pass=max_per_pass or DEFAULT_MAX_PER_PASS,
            )
    finally:
        await redis.aclose()


async def run_once(*, max_per_pass: int | None = None) -> dict[str, int]:
    async with _runner(max_per_pass) as runner:
        report = await runner.run_pass()
        result: dict[str, int] = report.as_dict()
        return result


async def run_forever(*, interval_seconds: int = 3600) -> None:
    from app.companion.runner import run_forever as loop
    from app.obs.logging import LOGGER, configure_logging
    from app.settings import get_settings

    configure_logging(get_settings().log_level)
    async with _runner() as runner:
        LOGGER.info("companion_started", interval_seconds=interval_seconds)
        await loop(runner, interval_seconds=interval_seconds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.companion.main")
    parser.add_argument("--once", action="store_true", help="one pass, then exit")
    parser.add_argument(
        "--interval", type=int, default=3600, help="seconds between passes"
    )
    parser.add_argument("--max", type=int, default=None, help="cap students per pass")
    args = parser.parse_args(argv)

    if args.once:
        print(json.dumps(asyncio.run(run_once(max_per_pass=args.max))))
        return 0
    try:
        asyncio.run(run_forever(interval_seconds=args.interval))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
