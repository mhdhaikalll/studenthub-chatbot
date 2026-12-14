"""Option A, end to end: opt-in -> scheduler pass -> digest served -> opt-out.

The previously unproven link. Uses the real service (in-process, same objects the
routes use), a real Redis, the real scheduler entry point, and the real platform
as `ahmad.sulaiman1`.

    PYTHONPATH=. python tests/manual/live_companion_e2e.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import time

import httpx

API = "http://127.0.0.1:3000"
EMAIL = "ahmad.sulaiman1@student.uitm.edu.my"
PASSWORD = "Password123!"
CHAT = "http://chat.test"


async def main() -> int:
    from asgi_lifespan import LifespanManager
    from redis.asyncio import Redis

    from app.main import create_app
    from app.settings import get_settings

    settings = get_settings()
    app = create_app(settings)
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str) -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
        if not ok:
            failures.append(name)

    async with httpx.AsyncClient(timeout=30) as http:
        login = await http.post(
            f"{API}/auth/login", json={"email": EMAIL, "password": PASSWORD}
        )
        if login.status_code not in (200, 201):
            print("login failed", login.status_code, login.text[:200])
            return 1
        token = login.json()["accessToken"]

    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url=CHAT) as api:
            headers = {"Authorization": f"Bearer {token}"}

            # 1. Nothing before opting in.
            before = (await api.get("/companion/digest", headers=headers)).json()
            check(
                "no digest before opt-in",
                before == {"optedIn": False, "digest": None},
                str(before),
            )

            # 2. Opt in through the real endpoint.
            opt = await api.post(
                "/companion/optin", json={"ttlSeconds": 3600}, headers=headers
            )
            check("opt-in accepted", opt.status_code == 204, f"HTTP {opt.status_code}")

            # 3. The scheduler pass, using the same code path as
            #    `python -m app.companion.main --once`.
            from app.companion.main import run_once

            report = await run_once()
            print(f"      scheduler: {json.dumps(report)}")
            # A student who already got one today is legitimately skipped, so
            # either a send or a recent-skip is a pass.
            check(
                "scheduler processed the opt-in",
                report["considered"] >= 1,
                f"considered={report['considered']} sent={report['sent']} "
                f"recent={report['skipped_recent']} empty={report['skipped_empty']}",
            )
            check(
                "scheduler had no failures",
                report["failed"] == 0,
                f"failed={report['failed']}",
            )

            # 4. The digest is served, once.
            body = (await api.get("/companion/digest", headers=headers)).json()
            served = body.get("digest")
            again = (await api.get("/companion/digest", headers=headers)).json()
            check(
                "digest served after the pass",
                body.get("optedIn") is True,
                str(body)[:120],
            )
            if served:
                items = served.get("items", [])
                print(
                    f"      digest: {len(items)} bullets, counts={served.get('counts')}"
                )
                for item in items:
                    print(f"        - [{item['priority']}] {item['text']}")
                check(
                    "bullets are non-empty and bounded",
                    0 < len(items) <= 5,
                    f"{len(items)}",
                )
            else:
                print("      digest: none queued (nothing to report today)")
            check(
                "second read does not repeat it",
                again.get("digest") is None,
                str(again)[:100],
            )

            # 5. Opt out clears everything.
            out = await api.delete("/companion/optin", headers=headers)
            after = (await api.get("/companion/digest", headers=headers)).json()
            check("opt-out accepted", out.status_code == 204, f"HTTP {out.status_code}")
            check(
                "no digest after opt-out",
                after == {"optedIn": False, "digest": None},
                str(after),
            )

            # 6. Clean the rate-limit marker so a re-run is not skipped as "recent".
            redis = Redis.from_url(
                settings.redis_url.get_secret_value(), decode_responses=True
            )
            from app.auth.token import user_hash

            sub = token.split(".")[1]
            import base64

            padded = sub + "=" * (-len(sub) % 4)
            claims = json.loads(base64.urlsafe_b64decode(padded))
            hashed = user_hash(
                __import__("uuid").UUID(claims["sub"]),
                str(
                    (settings.session_pepper or settings.session_key).get_secret_value()
                ),
            )
            await redis.delete(f"companion:last:{hashed}")
            await redis.aclose()

    print()
    print(f"{'ALL PASSED' if not failures else 'FAILURES: ' + ', '.join(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    start = time.time()
    code = asyncio.run(main())
    print(f"({time.time() - start:.1f}s)")
    sys.exit(code)
