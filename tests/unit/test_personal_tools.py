"""P3 personal tools: exact paths/params, field whitelisting, upstream failures."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
import respx

from app.agent.tools import REGISTRY, ToolContext
from app.clients.personal import PersonalClient
from app.clients.studenthub import StudentHubClient

API = "http://api.test"
ME = "3f1c2b4a-5d6e-4f70-8a9b-0c1d2e3f4a5b"
MENTOR = "9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d"
SPACE = "1b2c3d4e-5f60-4a7b-8c9d-0e1f2a3b4c5d"

ME_PAYLOAD = {
    "id": ME,
    "fullName": "Aiman Hussein",
    "studentId": "2023123456",
    "program": "Bachelor of Computer Science",
    "yearOfStudy": 2,
    "bio": "Databases and distributed systems.",
    "avatarUrl": None,
    "interest": ["#database"],
    "createdAt": "2026-01-14T08:00:00.000Z",
    "email": "aiman@student.uitm.edu.my",
    "role": "STUDENT",
    "isEmailVerified": True,
    "points": 7,
    "updatedAt": "2026-01-14T08:00:00.000Z",
}

AGENDA = {
    "data": [
        {
            "id": "t1",
            "sourceType": "TASK",
            "sourceId": None,
            "title": "Finish CSC584 lab report",
            "description": "Include the ERD.",
            "dueDate": "2026-11-26",
            "priority": "HIGH",
            "status": "TODO",
            "completedAt": None,
            "daysUntilDue": 3,
            "isOverdue": False,
            "editable": True,
            "link": None,
        },
        {
            "id": "s1",
            "sourceType": "MENTORING_SESSION",
            "sourceId": SPACE,
            "title": "Mentoring session",
            "description": None,
            "dueDate": "2026-11-20",
            "priority": None,
            "status": "Scheduled",
            "completedAt": None,
            "daysUntilDue": -3,
            "isOverdue": True,
            "editable": False,
            "link": f"/mentoring/{SPACE}",
        },
    ],
    "meta": {"from": "2026-11-16", "to": "2026-12-23", "total": 2, "truncated": False},
}


class Ctx:
    def __init__(self) -> None:
        self.http = httpx.AsyncClient()
        self.ctx = ToolContext(
            token="caller-jwt",
            client=StudentHubClient(self.http, API, 5.0),
            personal=PersonalClient(StudentHubClient(self.http, API, 5.0)),
        )

    async def close(self) -> None:
        await self.http.aclose()


async def run_tool(name: str, args: dict[str, Any] | None = None) -> Any:
    holder = Ctx()
    try:
        return await REGISTRY[name].handler(holder.ctx, args or {})
    finally:
        await holder.close()


def body(result: Any) -> dict[str, Any]:
    return result.model_dump()


@respx.mock
async def test_my_profile_reads_users_me_and_drops_email_and_student_id() -> None:
    route = respx.get(f"{API}/users/me").mock(
        return_value=httpx.Response(200, json=ME_PAYLOAD)
    )
    result = await run_tool("my_profile")

    assert route.called
    assert route.calls.last.request.headers["authorization"] == "Bearer caller-jwt"
    data = body(result)["data"][0]
    assert data["points"] == 7
    assert data["program"] == "Bachelor of Computer Science"
    # Private identifiers never reach the model.
    assert "email" not in data
    assert "studentId" not in data
    serialised = str(data)
    assert "aiman@student.uitm.edu.my" not in serialised
    assert "2023123456" not in serialised


@respx.mock
async def test_my_agenda_passes_date_range_and_keeps_server_computed_days() -> None:
    route = respx.get(f"{API}/planner/agenda").mock(
        return_value=httpx.Response(200, json=AGENDA)
    )
    result = await run_tool("my_agenda", {"from": "2026-11-16", "to": "2026-12-23"})
    params = route.calls.last.request.url.params
    assert params["from"] == "2026-11-16"
    assert params["to"] == "2026-12-23"

    payload = body(result)
    assert payload["meta"]["overdue"] == 1
    assert payload["meta"]["from"] == "2026-11-16"
    task, session = payload["data"]
    # The platform's own numbers are forwarded, never recomputed here.
    assert task["daysUntilDue"] == 3
    assert session["daysUntilDue"] == -3
    assert session["kind"] == "MENTORING_SESSION"


@respx.mock
async def test_my_agenda_without_range_lets_the_api_default() -> None:
    route = respx.get(f"{API}/planner/agenda").mock(
        return_value=httpx.Response(200, json=AGENDA)
    )
    await run_tool("my_agenda")
    params = route.calls.last.request.url.params
    assert "from" not in params
    assert "to" not in params


@respx.mock
async def test_my_notifications_unread_only_and_partial_page_flag() -> None:
    route = respx.get(f"{API}/notifications").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "n1",
                        "userId": ME,
                        "type": "MENTORING_REQUEST",
                        "title": "New request",
                        "message": "Siti wants mentoring.",
                        "referenceId": "r1",
                        "isRead": False,
                        "createdAt": "2026-11-20T08:00:00.000Z",
                    }
                ],
                "meta": {"page": 1, "limit": 10, "total": 42, "totalPages": 5},
            },
        )
    )
    result = await run_tool("my_notifications", {"unreadOnly": True, "limit": 10})

    params = route.calls.last.request.url.params
    # The API's parameter is `unreadOnly`; `isRead` is rejected as an unknown key.
    assert params["unreadOnly"] == "true"
    assert "isRead" not in params
    payload = body(result)
    assert payload["meta"]["unreadInPage"] == 1
    # 42 total but one row: "all caught up" must stay conditional.
    assert payload["meta"]["pageIsPartial"] is True
    assert "userId" not in payload["data"][0]


@respx.mock
async def test_my_mentoring_reports_the_callers_role_per_space() -> None:
    route = respx.get(f"{API}/mentoring/spaces").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": SPACE,
                    "status": "ACTIVE",
                    "title": "Databases mentorship",
                    "goalSummary": "Pass CSC584.",
                    "mentorId": MENTOR,
                    "menteeId": ME,
                    "role": "MENTEE",
                    "startedAt": "2026-11-01T08:00:00.000Z",
                    "endedAt": None,
                    "endReason": None,
                    "mentor": {"id": MENTOR, "fullName": "Siti", "avatarUrl": None},
                    "mentee": {"id": ME, "fullName": "Aiman", "avatarUrl": None},
                }
            ],
        )
    )
    result = await run_tool("my_mentoring")
    assert route.calls.last.request.url.params["status"] == "ACTIVE"
    data = body(result)["data"][0]
    assert data["myRole"] == "MENTEE"
    assert data["partnerName"] == "Siti"
    assert data["url"] == f"/mentoring/{SPACE}"
    # No space citations: the citation contract has no kind for them.
    assert body(result)["citations"] == []


@respx.mock
async def test_recommend_mentors_are_marked_personalized() -> None:
    route = respx.get(f"{API}/mentors/recommended").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": "m1",
                    "userId": MENTOR,
                    "expertise": ["database"],
                    "description": "Databases",
                    "availability": "Weekends",
                    "level": "ADVANCED",
                    "courseCodes": ["CSC584"],
                    "maxMentees": 3,
                    "isActive": True,
                    "ratingAvg": 4.8,
                    "ratingCount": 9,
                    "sessionsHeld": 3,
                    "completedMentorships": 1,
                    "responseHours": 2,
                    "mentor": {"id": MENTOR, "fullName": "Siti", "avatarUrl": None},
                    "role": "MENTOR",
                }
            ],
        )
    )
    result = await run_tool("recommend_mentors", {"courseCode": "CSC584", "limit": 3})
    params = route.calls.last.request.url.params
    assert params["courseCode"] == "CSC584"
    assert params["limit"] == "3"
    payload = body(result)
    assert payload["meta"]["personalized"] is True
    assert payload["data"][0]["fullName"] == "Siti"
    assert payload["citations"][0]["kind"] == "mentor"


@respx.mock
async def test_mentor_availability_uses_platform_windows() -> None:
    route = respx.get(f"{API}/mentors/{MENTOR}/availability").mock(
        return_value=httpx.Response(
            200,
            json={
                "timezone": "Asia/Kuala_Lumpur",
                "from": "2026-11-24",
                "to": "2026-11-30",
                "slots": [],
                "windows": [
                    {
                        "date": "2026-11-24",
                        "weekday": 1,
                        "startTime": "10:00",
                        "endTime": "12:00",
                    }
                ],
            },
        )
    )
    result = await run_tool(
        "mentor_availability", {"mentorId": MENTOR, "from": "2026-11-24"}
    )
    assert route.calls.last.request.url.params["from"] == "2026-11-24"
    payload = body(result)
    assert payload["meta"]["timezone"] == "Asia/Kuala_Lumpur"
    assert payload["data"] == [
        {"date": "2026-11-24", "startTime": "10:00", "endTime": "12:00"}
    ]


@respx.mock
async def test_mentor_availability_rejects_a_non_uuid() -> None:
    with pytest.raises(ValueError):
        await run_tool("mentor_availability", {"mentorId": "siti"})


@respx.mock
async def test_upstream_401_is_returned_as_an_typed_error() -> None:
    """The loop converts this to AUTH_EXPIRED and ends the turn."""
    from app.clients.errors import AuthExpired

    respx.get(f"{API}/users/me").mock(
        return_value=httpx.Response(401, json={"statusCode": 401, "message": "x"})
    )
    with pytest.raises(AuthExpired):
        await run_tool("my_profile")


async def test_personal_tools_refuse_to_run_without_a_personal_client() -> None:
    """A context built by the public-only path must fail loudly, not call out."""
    async with httpx.AsyncClient() as http:
        ctx = ToolContext(token="t", client=StudentHubClient(http, API, 5.0))
        with pytest.raises(RuntimeError):
            await REGISTRY["my_profile"].handler(ctx, {})
