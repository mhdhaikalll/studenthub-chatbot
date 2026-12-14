"""Option A: the digest is deterministic, traced to real fields, and quiet.

The rules worth enforcing in tests:
- every bullet comes from a field the API returned (no invented urgency),
- empty is a valid digest, and is not sent,
- one failing source never costs the student the rest,
- one failing student never stops the pass,
- the digest is read once.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
import respx

from app.agent.prompt import caller_facts  # noqa: F401 - ensures no import drift
from app.clients.personal import PersonalClient
from app.clients.studenthub import StudentHubClient
from app.companion.digest import build_digest, generate
from app.companion.models import MAX_BULLETS, DigestItem, Priority, compose
from app.companion.runner import CompanionRunner
from app.companion.signals import (
    SignalReport,
    _notification_url,
    agenda_signals,
    collect,
    mentoring_signals,
    new_content_signals,
    notification_signals,
)
from app.companion.store import DigestStore

API = "http://api.test"
ME = {
    "id": "3f1c2b4a-5d6e-4f70-8a9b-0c1d2e3f4a5b",
    "fullName": "Ahmad",
    "studentId": "2023123456",
    "program": "Multimedia Computing",
    "yearOfStudy": 3,
    "bio": None,
    "avatarUrl": None,
    "interest": ["#database"],
    "createdAt": "2026-01-14T08:00:00.000Z",
    "email": "ahmad@student.uitm.edu.my",
    "role": "STUDENT",
    "isEmailVerified": True,
    "points": 10,
    "updatedAt": "2026-01-14T08:00:00.000Z",
}


def agenda(*rows: dict[str, Any]) -> dict[str, Any]:
    return {
        "data": list(rows),
        "meta": {
            "from": "2026-11-23",
            "to": "2026-11-30",
            "total": len(rows),
            "truncated": False,
        },
    }


def task(**overrides: Any) -> dict[str, Any]:
    base = {
        "id": "t1",
        "sourceType": "TASK",
        "title": "CSC584 lab report",
        "dueDate": "2026-11-26",
        "priority": "HIGH",
        "status": "TODO",
        "daysUntilDue": 3,
        "isOverdue": False,
        "editable": True,
        "link": None,
    }
    base.update(overrides)
    return base


def personal_with(http: httpx.AsyncClient) -> PersonalClient:
    return PersonalClient(StudentHubClient(http, API, 5.0))


# ---- composition ----


def test_overdue_outranks_due_soon_and_unread() -> None:
    items = [
        DigestItem(Priority.UNREAD, "unread", key="n1"),
        DigestItem(Priority.DUE_SOON, "due", key="d1", rank=2),
        DigestItem(Priority.OVERDUE, "overdue", key="o1", rank=1),
    ]
    assert [item.text for item in compose(items)] == ["overdue", "due", "unread"]


def test_urgent_rank_wins_inside_a_band() -> None:
    items = [
        DigestItem(Priority.DUE_SOON, "in 5 days", key="a", rank=5),
        DigestItem(Priority.DUE_SOON, "tomorrow", key="b", rank=1),
    ]
    assert [item.text for item in compose(items)] == ["tomorrow", "in 5 days"]


def test_duplicate_events_appear_once() -> None:
    """An agenda row and a notification can describe the same thing."""
    items = [
        DigestItem(Priority.DUE_SOON, "task", key="same"),
        DigestItem(Priority.UNREAD, "notification", key="same"),
    ]
    assert len(compose(items)) == 1


def test_cap_is_enforced() -> None:
    items = [DigestItem(Priority.DUE_SOON, f"x{i}", key=f"k{i}") for i in range(20)]
    assert len(compose(items)) == MAX_BULLETS


def test_bullets_are_shortened_but_keep_the_urgency_prefix() -> None:
    long_title = "A" * 400
    digest = build_digest(
        SignalReport(
            items=[
                DigestItem(
                    Priority.OVERDUE, f"Overdue by 2 days: {long_title}", key="a"
                )
            ],
            counts={},
            failed=[],
        )
    )
    text = digest.items[0].text
    assert len(text) <= 160
    assert text.startswith("Overdue by 2 days: ")


def test_empty_report_is_a_valid_digest() -> None:
    digest = build_digest(SignalReport(items=[], counts={"agenda": 0}, failed=[]))
    assert digest.empty
    assert digest.to_dict()["empty"] is True


# ---- signals ----


@respx.mock
async def test_agenda_signals_report_overdue_and_due_soon() -> None:
    respx.get(f"{API}/planner/agenda").mock(
        return_value=httpx.Response(
            200,
            json=agenda(
                task(id="a", title="Late report", daysUntilDue=-2, isOverdue=True),
                task(id="b", title="Report soon", daysUntilDue=1),
                task(id="c", title="Distant work", daysUntilDue=20),
                task(id="d", title="Finished", daysUntilDue=1, status="COMPLETED"),
            ),
        )
    )
    async with httpx.AsyncClient() as http:
        items = await agenda_signals(personal_with(http), "t")

    texts = [item.text for item in items]
    assert "Overdue by 2 days: Late report" in texts
    assert "Due tomorrow: Report soon" in texts
    # Outside the window and completed work are not "today" news.
    assert not any("Distant" in text or "Finished" in text for text in texts)


@respx.mock
async def test_agenda_uses_the_platforms_day_count_not_its_own() -> None:
    """Timezone drift is the classic bug here; the server's number is trusted."""
    respx.get(f"{API}/planner/agenda").mock(
        return_value=httpx.Response(200, json=agenda(task(daysUntilDue=0)))
    )
    async with httpx.AsyncClient() as http:
        items = await agenda_signals(personal_with(http), "t")
    assert items[0].text == "Due today: CSC584 lab report"


@respx.mock
async def test_notifications_are_title_only() -> None:
    """The digest must not reproduce a notification body."""
    respx.get(f"{API}/notifications").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "n1",
                        "type": "MENTORING_DECISION",
                        "title": "Siti confirmed Thursday",
                        "message": "PRIVATE BODY TEXT",
                        "referenceId": "s1",
                        "isRead": False,
                        "createdAt": "2026-11-23T01:00:00.000Z",
                    }
                ],
                "meta": {"page": 1, "limit": 20, "total": 1, "totalPages": 1},
            },
        )
    )
    async with httpx.AsyncClient() as http:
        items = await notification_signals(personal_with(http), "t")
    assert items[0].text == "Siti confirmed Thursday"
    assert "PRIVATE BODY" not in items[0].text
    assert items[0].url == "/mentoring/requests/s1"


@pytest.mark.parametrize(
    ("kind", "ref", "url"),
    [
        ("DISCUSSION_COMMENT", "d1", "/discussions/d1"),
        ("MENTORING_REQUEST", "r1", "/mentoring/requests/r1"),
        ("MENTORING_SESSION", "s1", "/mentoring/spaces"),
        ("MENTORING_REPORT", "x1", "/mentoring/safety"),
        ("WORKSPACE_INVITATION", "w1", "/workspaces/w1"),
        ("PLANNER_REMINDER", "t1", "/planner/tasks/t1"),
        ("BADGE", "b1", "/profile?tab=badges"),
        ("SYSTEM", "x", None),
        ("DIRECT_MESSAGE", "x", None),
        ("REPORT", "x", None),
        ("MENTORING_DECISION", None, None),
    ],
)
def test_notification_links_match_the_frontend_routes(
    kind: str, ref: str | None, url: str | None
) -> None:
    """Mirrors destinationFor() in frontend-v3/src/lib/notifications-api.ts."""
    assert _notification_url(kind, ref) == url


@respx.mock
async def test_mentoring_items_link_to_the_space_page() -> None:
    """`/mentoring/<id>` is not a frontend route; the space page is."""
    party = {"id": "u", "fullName": "Siti", "avatarUrl": None}
    respx.get(f"{API}/mentoring/spaces").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": "sp1",
                    "status": "ACTIVE",
                    "title": "Database revision",
                    "mentorId": "m",
                    "menteeId": "s",
                    "role": "MENTEE",
                    "mentor": party,
                    "mentee": {**party, "fullName": "Ahmad"},
                }
            ],
        )
    )
    async with httpx.AsyncClient() as http:
        items = await mentoring_signals(personal_with(http), "t")
    assert items[0].url == "/mentoring/spaces/sp1"
    assert "Siti" in items[0].text


@respx.mock
async def test_since_filters_out_old_notifications() -> None:
    respx.get(f"{API}/notifications").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "n1",
                        "type": "SYSTEM",
                        "title": "Old news",
                        "message": "x",
                        "referenceId": None,
                        "isRead": False,
                        "createdAt": "2026-11-01T00:00:00.000Z",
                    }
                ],
                "meta": {"page": 1, "limit": 20, "total": 1, "totalPages": 1},
            },
        )
    )
    since = datetime(2026, 11, 20, tzinfo=UTC)
    async with httpx.AsyncClient() as http:
        items = await notification_signals(personal_with(http), "t", since=since)
    assert items == []


@respx.mock
async def test_new_content_uses_the_students_own_interest_tags() -> None:
    respx.get(f"{API}/users/me").mock(return_value=httpx.Response(200, json=ME))
    route = respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d",
                        "title": "Normalisation slides",
                        "description": None,
                        "fileName": "n.pdf",
                        "fileType": "pdf",
                        "fileSize": 1,
                        "courseCode": "CSC584",
                        "category": "Slides",
                        "tags": ["database"],
                        "createdAt": "2026-11-22T02:00:00.000Z",
                        "updatedAt": "2026-11-22T02:00:00.000Z",
                        "uploaderId": ME["id"],
                        "uploader": {
                            "id": ME["id"],
                            "fullName": "A",
                            "avatarUrl": None,
                        },
                        "_count": {"bookmarks": 0, "downloads": 0},
                        "downloadCost": 1,
                        "viewerHasAccess": False,
                        "viewerHasBookmarked": False,
                    }
                ],
                "meta": {
                    "page": 1,
                    "limit": 5,
                    "total": 1,
                    "totalPages": 1,
                    "personalized": False,
                    "candidateWindow": 0,
                    "truncated": False,
                },
            },
        )
    )
    async with httpx.AsyncClient() as http:
        items = await new_content_signals(personal_with(http), "t")

    # The hashtag form of the interest is normalised before it is sent.
    assert route.calls.last.request.url.params["tag"] == "database"
    assert items[0].text == "New in database: Normalisation slides"


# ---- failure isolation ----


@respx.mock
async def test_one_failing_source_does_not_cost_the_rest() -> None:
    respx.get(f"{API}/planner/agenda").mock(
        return_value=httpx.Response(200, json=agenda(task(daysUntilDue=1)))
    )
    respx.get(f"{API}/notifications").mock(return_value=httpx.Response(500, json={}))
    respx.get(f"{API}/mentoring/spaces").mock(return_value=httpx.Response(200, json=[]))
    respx.get(f"{API}/users/me").mock(return_value=httpx.Response(500, json={}))
    async with httpx.AsyncClient() as http:
        report = await collect(personal_with(http), "t")

    assert "notifications" in report.failed
    assert any(item.source == "agenda" for item in report.items)


@respx.mock
async def test_a_wholly_failing_account_produces_an_empty_digest_not_an_error() -> None:
    for path in ("/planner/agenda", "/notifications", "/mentoring/spaces", "/users/me"):
        respx.get(f"{API}{path}").mock(return_value=httpx.Response(500, json={}))
    async with httpx.AsyncClient() as http:
        digest = await generate(personal_with(http), "t")
    assert digest.empty
    assert digest.counts["failed"] == 4


# ---- store + runner ----


class FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, Any] = {}
        self.ttl: dict[str, int] = {}
        self.environment: dict[str, str] = {}

    async def set(self, key, value, ex=None, nx=False, px=None):
        if nx and key in self.store:
            return None
        self.store[key] = value
        if ex:
            self.ttl[key] = ex
        return True

    async def get(self, key):
        return self.store.get(key)

    async def getdel(self, key):
        return self.store.pop(key, None)

    async def delete(self, key):
        self.store.pop(key, None)
        return 1

    async def scan_iter(self, match, count=100):
        import fnmatch

        for key in list(self.store):
            if fnmatch.fnmatchcase(key, match):
                yield key

    async def aclose(self):
        return None


async def test_opt_in_stores_only_an_encrypted_token() -> None:
    store = DigestStore(FakeRedis())
    await store.opt_in("h1", "enc-blob", 3600)
    optin = await store.optin_for("h1")
    assert optin is not None
    assert optin.enc_token == "enc-blob"


async def test_digest_is_read_once() -> None:
    store = DigestStore(FakeRedis())
    report = SignalReport(
        items=[DigestItem(Priority.DUE_SOON, "Due tomorrow: x", key="k")],
        counts={},
        failed=[],
    )
    digest = build_digest(report)
    await store.put_digest("h1", digest)

    first = await store.take_digest("h1")
    second = await store.take_digest("h1")
    assert first is not None and first["empty"] is False
    assert second is None


async def test_once_per_day_is_enforced() -> None:
    store = DigestStore(FakeRedis())
    assert await store.should_send("h1", min_interval_seconds=3600)
    await store.mark_digest_sent("h1", time.time())
    assert not await store.should_send("h1", min_interval_seconds=3600)
    tomorrow = time.time() + 86400
    assert await store.should_send("h1", min_interval_seconds=3600, now=tomorrow)


@respx.mock
async def test_runner_sends_a_digest_for_a_student_with_news() -> None:
    respx.get(f"{API}/planner/agenda").mock(
        return_value=httpx.Response(200, json=agenda(task(daysUntilDue=1)))
    )
    respx.get(f"{API}/notifications").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [],
                "meta": {"page": 1, "limit": 20, "total": 0, "totalPages": 0},
            },
        )
    )
    respx.get(f"{API}/mentoring/spaces").mock(return_value=httpx.Response(200, json=[]))
    respx.get(f"{API}/users/me").mock(return_value=httpx.Response(200, json=ME))
    respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [],
                "meta": {
                    "page": 1,
                    "limit": 5,
                    "total": 0,
                    "totalPages": 0,
                    "personalized": False,
                    "candidateWindow": 0,
                    "truncated": False,
                },
            },
        )
    )

    redis = FakeRedis()
    store = DigestStore(redis)
    await store.opt_in("h1", "blob", 3600)
    async with httpx.AsyncClient() as http:
        runner = CompanionRunner(
            store=store,
            client=StudentHubClient(http, API, 5.0),
            decrypt=lambda _blob: "token",
        )
        report = await runner.run_pass()

    assert report.sent == 1
    payload = await store.take_digest("h1")
    assert payload is not None and payload["items"][0]["text"].startswith(
        "Due tomorrow"
    )


@respx.mock
async def test_runner_skips_a_quiet_student_without_contacting_them() -> None:
    """No news means no notification; "nothing happened" is not worth a nudge."""
    respx.get(f"{API}/planner/agenda").mock(
        return_value=httpx.Response(200, json=agenda())
    )
    respx.get(f"{API}/notifications").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [],
                "meta": {"page": 1, "limit": 20, "total": 0, "totalPages": 0},
            },
        )
    )
    respx.get(f"{API}/mentoring/spaces").mock(return_value=httpx.Response(200, json=[]))
    respx.get(f"{API}/users/me").mock(
        return_value=httpx.Response(200, json={**ME, "interest": []})
    )

    store = DigestStore(FakeRedis())
    await store.opt_in("h1", "blob", 3600)
    async with httpx.AsyncClient() as http:
        runner = CompanionRunner(
            store=store, client=StudentHubClient(http, API, 5.0), decrypt=lambda _b: "t"
        )
        report = await runner.run_pass()

    assert report.skipped_empty == 1
    assert report.sent == 0
    assert await store.take_digest("h1") is None


@respx.mock
async def test_one_failing_student_does_not_stop_the_pass() -> None:
    respx.get(f"{API}/planner/agenda").mock(side_effect=httpx.ConnectError("down"))

    store = DigestStore(FakeRedis())
    for user in ("h1", "h2", "h3"):
        await store.opt_in(user, "blob", 3600)
    async with httpx.AsyncClient() as http:
        runner = CompanionRunner(
            store=store, client=StudentHubClient(http, API, 5.0), decrypt=lambda _b: "t"
        )
        report = await runner.run_pass()

    assert report.considered == 3
    # Each source fails in isolation, so the digest is empty rather than an error:
    # we know we could not look, not that the student has nothing. Nothing is sent.
    assert report.sent == 0
    assert report.skipped_empty == 3
    assert await store.take_digest("h1") is None


async def test_an_unreadable_token_drops_the_opt_in_instead_of_retrying() -> None:
    store = DigestStore(FakeRedis())
    await store.opt_in("h1", "blob", 3600)

    def broken(_blob: str) -> str:
        raise ValueError("bad blob")

    runner = CompanionRunner(
        store=store,
        client=None,
        decrypt=broken,  # type: ignore[arg-type]
    )
    report = await runner.run_pass()

    assert report.dropped_token == 1
    assert await store.optin_for("h1") is None


async def test_a_stopped_student_is_left_alone() -> None:
    store = DigestStore(FakeRedis())
    await store.opt_in("h1", "blob", 3600)
    await store.stop("h1")
    runner = CompanionRunner(
        store=store,
        client=None,
        decrypt=lambda _b: "t",  # type: ignore[arg-type]
    )
    report = await runner.run_pass()
    assert report.skipped_stopped == 1


async def test_cap_is_hard() -> None:
    store = DigestStore(FakeRedis())
    for index in range(10):
        await store.opt_in(f"h{index}", "blob", 3600)
    runner = CompanionRunner(
        store=store,
        client=None,
        decrypt=lambda _b: "t",
        max_per_pass=3,  # type: ignore[arg-type]
    )
    report = await runner.run_pass()
    assert report.considered == 3


# ---- HTTP surface ----


@pytest.fixture
async def client(monkeypatch) -> Any:
    from asgi_lifespan import LifespanManager

    import app.main as main_module
    from app.main import create_app
    from tests.unit.test_app import make_settings

    redis = FakeRedis()
    monkeypatch.setattr(main_module.Redis, "from_url", lambda *a, **k: redis)
    app = create_app(make_settings())
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://chat.test"
        ) as http:
            http.redis = redis  # type: ignore[attr-defined]
            yield http


def bearer() -> dict[str, str]:
    import jwt

    token = jwt.encode(
        {"sub": "3f1c2b4a-5d6e-4f70-8a9b-0c1d2e3f4a5b", "ver": 1, "exp": 2_000_000_000},
        "a-sufficiently-long-secret",
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {token}"}


async def test_opt_in_then_digest_returns_null_until_one_is_built(client) -> None:
    headers = bearer()
    assert (
        await client.post("/companion/optin", json={}, headers=headers)
    ).status_code == 204

    body = (await client.get("/companion/digest", headers=headers)).json()
    assert body == {"optedIn": True, "digest": None}


async def test_digest_endpoint_is_read_once(client) -> None:
    headers = bearer()
    await client.post("/companion/optin", json={}, headers=headers)
    hashed = None
    for key in client.redis.store:  # type: ignore[attr-defined]
        if key.startswith("companion:optin:"):
            hashed = key.removeprefix("companion:optin:")
    await client.redis.set(  # type: ignore[attr-defined]
        f"companion:pending:{hashed}",
        json.dumps({"items": [{"text": "Due today: x"}], "empty": False}),
    )
    first = (await client.get("/companion/digest", headers=headers)).json()
    second = (await client.get("/companion/digest", headers=headers)).json()
    assert first["digest"]["items"][0]["text"] == "Due today: x"
    assert second["digest"] is None


async def test_digest_is_not_served_without_opt_in(client) -> None:
    body = (await client.get("/companion/digest", headers=bearer())).json()
    assert body == {"optedIn": False, "digest": None}


async def test_opt_out_removes_everything(client) -> None:
    headers = bearer()
    await client.post("/companion/optin", json={}, headers=headers)
    assert (await client.delete("/companion/optin", headers=headers)).status_code == 204
    body = (await client.get("/companion/digest", headers=headers)).json()
    assert body == {"optedIn": False, "digest": None}


async def test_opt_in_requires_auth(client) -> None:
    assert (await client.post("/companion/optin", json={})).status_code == 401


async def test_opt_in_ttl_is_bounded(client) -> None:
    response = await client.post(
        "/companion/optin", json={"ttlSeconds": 99999999}, headers=bearer()
    )
    assert response.status_code == 422
