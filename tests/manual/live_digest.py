"""Live check: build a real digest for a real student (Option A).

Not a test. Proves the digest is derived from the platform, not from fixtures.

    python tests/manual/live_digest.py
"""

import asyncio
import json
import sys

import httpx

API = "http://127.0.0.1:3000"
EMAIL = "ahmad.sulaiman1@student.uitm.edu.my"
PASSWORD = "Password123!"


async def main() -> int:
    from app.clients.personal import PersonalClient
    from app.clients.studenthub import StudentHubClient
    from app.companion.digest import generate

    async with httpx.AsyncClient(timeout=30) as http:
        login = await http.post(
            f"{API}/auth/login", json={"email": EMAIL, "password": PASSWORD}
        )
        if login.status_code not in (200, 201):
            print("login failed", login.status_code, login.text[:200])
            return 1
        token = login.json()["accessToken"]

        personal = PersonalClient(StudentHubClient(http, API, 20))
        digest = await generate(personal, token)

    payload = digest.to_dict()
    print(json.dumps(payload, indent=2))

    # Assertions a reviewer would make by eye, encoded.
    bullets = payload["items"]
    print(f"\nbullets: {len(bullets)} (cap 5)")
    print(f"counts: {payload['counts']}")
    assert len(bullets) <= 5
    for bullet in bullets:
        assert bullet["text"], "empty bullet"
        assert len(bullet["text"]) <= 160
        assert bullet["source"] in {"agenda", "notifications", "mentoring", "content"}
    print("digest is well-formed")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
