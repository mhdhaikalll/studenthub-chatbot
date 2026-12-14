"""`python -m app.preflight` — checks a deployment before it takes traffic.

Everything here is something that has actually gone wrong in practice: a JWT
secret that does not match the API (every request 401s), a missing embedding
provider (silent keyword-only retrieval), a pgvector schema at the wrong width,
and budgets that exceed the platform's own throttle.

Exit code 0 means "fit to serve"; non-zero lists what to fix. It reads the same
Settings the app does, so a passing preflight means the app will boot.

    python -m app.preflight --token <a real caller's JWT>

Without `--token` the checks that need a caller are skipped and reported as such.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass

import httpx

from app.settings import Settings

PLATFORM_THROTTLE_PER_MIN = 100  # backend-v2 app.module.ts: ttl 60s, limit 100
MAX_UPSTREAM_CALLS_PER_TURN = (
    3  # retrieval search + the tool the model picks + retry room
)


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def _check_budgets(settings: Settings) -> Check:
    """The bot must not be the reason a student is throttled out of the real app."""
    worst_case = settings.budget_turns_per_min * MAX_UPSTREAM_CALLS_PER_TURN
    ok = worst_case < PLATFORM_THROTTLE_PER_MIN
    return Check(
        "budget vs platform throttle",
        ok,
        f"{settings.budget_turns_per_min} turns/min x "
        f"{MAX_UPSTREAM_CALLS_PER_TURN} calls = {worst_case}/min against the "
        f"platform's {PLATFORM_THROTTLE_PER_MIN}/min"
        + ("" if ok else " — lower BUDGET_TURNS_PER_MIN"),
    )


async def _check_upstream(settings: Settings, token: str | None) -> list[Check]:
    checks: list[Check] = []
    base = settings.api_base_url
    async with httpx.AsyncClient(timeout=settings.upstream_timeout_seconds) as http:
        try:
            response = await http.get(f"{base}/")
            checks.append(
                Check(
                    "platform reachable",
                    response.status_code < 500,
                    f"GET / -> {response.status_code}",
                )
            )
        except httpx.HTTPError as exc:
            checks.append(Check("platform reachable", False, f"{type(exc).__name__}"))
            return checks

        if not token:
            checks.append(
                Check("JWT_SECRET accepted by the API", True, "skipped (pass --token)")
            )
            return checks

        try:
            response = await http.get(
                f"{base}/users/me", headers={"Authorization": f"Bearer {token}"}
            )
        except httpx.HTTPError as exc:
            checks.append(
                Check("JWT_SECRET accepted by the API", False, f"{type(exc).__name__}")
            )
            return checks
        checks.append(
            Check(
                "JWT_SECRET accepted by the API",
                response.status_code == 200,
                f"GET /users/me -> {response.status_code}"
                + (
                    " — JWT_SECRET does not match the API's (or the token expired)"
                    if response.status_code == 401
                    else ""
                ),
            )
        )
    return checks


async def _check_embeddings(settings: Settings) -> Check:
    from app.llm.embedding import build_embedder

    embedder = build_embedder(
        provider=settings.embedding_provider,
        model=settings.embedding_model,
        api_key=settings.effective_embedding_api_key,
        dimension=settings.embedding_dim,
        api_base=settings.effective_embedding_base_url,
    )
    try:
        vectors = await embedder.embed(["preflight"])
    except Exception as exc:
        return Check(
            "embedding provider",
            False,
            f"{type(exc).__name__}: {exc} — retrieval would be keyword-only",
        )
    if not vectors or len(vectors[0]) != settings.embedding_dim:
        got = len(vectors[0]) if vectors and vectors[0] else 0
        return Check(
            "embedding provider",
            False,
            f"returned {got} dims, EMBEDDING_DIM is {settings.embedding_dim}",
        )
    return Check(
        "embedding provider",
        True,
        f"{settings.embedding_model} -> {len(vectors[0])} dims",
    )


async def _check_vector_schema(settings: Settings) -> Check:
    from app.retrieval.vectors import PgVectorStore

    store = PgVectorStore(settings.vector_url.get_secret_value())
    try:
        await store.assert_dimension(settings.embedding_dim)
    except Exception as exc:
        return Check("pgvector schema", False, str(exc))
    return Check(
        "pgvector schema", True, f"matches EMBEDDING_DIM {settings.embedding_dim}"
    )


async def _check_redis(settings: Settings) -> Check:
    from redis.asyncio import Redis

    redis = Redis.from_url(settings.redis_url.get_secret_value(), decode_responses=True)
    try:
        await asyncio.wait_for(redis.ping(), timeout=3)
    except Exception as exc:
        return Check("redis", False, f"{type(exc).__name__}")
    finally:
        await redis.aclose()
    return Check("redis", True, "reachable")


async def run(token: str | None) -> list[Check]:
    from app.settings import get_settings

    settings = get_settings()
    checks = [_check_budgets(settings)]
    checks.extend(await _check_upstream(settings, token))
    checks.append(await _check_redis(settings))
    if settings.retrieval_mode == "hybrid":
        checks.append(await _check_vector_schema(settings))
        checks.append(await _check_embeddings(settings))
    else:
        # Keyword mode is a supported deployment: there is no embedder to check,
        # and reporting it as a failure would teach operators to ignore the output.
        checks.append(
            Check(
                "retrieval mode",
                True,
                "keyword — no embedding provider needed (set RETRIEVAL_MODE=hybrid "
                "to enable semantic search)",
            )
        )
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.preflight")
    parser.add_argument("--token", default=None, help="a real caller's JWT")
    args = parser.parse_args(argv)

    try:
        checks = asyncio.run(run(args.token))
    except Exception as exc:
        print(f"FAIL  configuration: {type(exc).__name__}: {exc}")
        return 1

    width = max(len(check.name) for check in checks)
    for check in checks:
        print(
            f"{'PASS' if check.ok else 'FAIL'}  {check.name:<{width}}  {check.detail}"
        )
    failed = [check for check in checks if not check.ok]
    print()
    print(f"{len(checks) - len(failed)}/{len(checks)} checks pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
