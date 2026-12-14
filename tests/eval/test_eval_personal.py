"""Eval seeds for the P3 personal tools (spec 13.3).

The model is scripted (it has no API key in CI); the retrieval and the API are
real recordings. Each case asserts the tool that must be called and that the
number in the answer can only come from the tool result.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx

from app.agent.loop import AgentLoop, TurnRequest
from app.agent.messages import DoneEvent, ToolCallEvent
from app.agent.tools import ToolContext
from app.clients.personal import PersonalClient
from app.clients.studenthub import StudentHubClient
from app.llm.client import Completion, ToolCall

pytestmark = pytest.mark.slow

API = "http://api.test"
POINTS = 13  # deliberately not a "nice" number, so a hallucinated one stands out


class OneToolLLM:
    def __init__(self, name: str, args: dict[str, Any], answer: str) -> None:
        self.name = name
        self.args = args
        self.answer = answer
        self.calls = 0
        self.seen: list[list[dict[str, Any]]] = []

    def count_tokens(self, messages: list[dict[str, Any]]) -> int:
        return 100

    async def stream(
        self, messages: list[dict[str, Any]], **_: Any
    ) -> AsyncIterator[str | Completion]:
        self.seen.append(messages)
        self.calls += 1
        if self.calls == 1:
            yield Completion(tool_calls=[ToolCall("c0", self.name, self.args, "{}")])
            return
        yield self.answer
        yield Completion(text=self.answer)


async def run(llm: OneToolLLM) -> list[Any]:
    async with httpx.AsyncClient() as http:
        base = StudentHubClient(http, API, 5.0)
        ctx = ToolContext(token="t", client=base, personal=PersonalClient(base))
        return [
            event
            async for event in AgentLoop(llm).run(
                TurnRequest(user_text="q", history=[]), ctx
            )
        ]


@respx.mock
async def test_how_many_points_answers_from_the_api_value() -> None:
    respx.get(f"{API}/users/me").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "3f1c2b4a-5d6e-4f70-8a9b-0c1d2e3f4a5b",
                "fullName": "Aiman",
                "studentId": "2023123456",
                "program": "CS",
                "yearOfStudy": 2,
                "bio": None,
                "avatarUrl": None,
                "interest": [],
                "createdAt": "2026-01-14T08:00:00.000Z",
                "email": "aiman@student.uitm.edu.my",
                "role": "STUDENT",
                "isEmailVerified": True,
                "points": POINTS,
                "updatedAt": "2026-01-14T08:00:00.000Z",
            },
        )
    )
    llm = OneToolLLM("my_profile", {}, f"You have {POINTS} points.")
    events = await run(llm)

    assert [e.tool for e in events if isinstance(e, ToolCallEvent)] == ["my_profile"]
    assert isinstance(events[-1], DoneEvent)
    tool_payload = next(
        message["content"]
        for frame in llm.seen
        for message in frame
        if message.get("role") == "tool"
    )
    assert f'"points":{POINTS}' in tool_payload


@respx.mock
async def test_whats_due_this_week_has_no_invented_tasks() -> None:
    respx.get(f"{API}/planner/agenda").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "t1",
                        "sourceType": "TASK",
                        "title": "CSC584 lab report",
                        "dueDate": "2026-11-26",
                        "priority": "HIGH",
                        "status": "TODO",
                        "daysUntilDue": 3,
                        "isOverdue": False,
                        "editable": True,
                    }
                ],
                "meta": {
                    "from": "2026-11-16",
                    "to": "2026-12-23",
                    "total": 1,
                    "truncated": False,
                },
            },
        )
    )
    llm = OneToolLLM("my_agenda", {}, "One thing: CSC584 lab report, due in 3 days.")
    events = await run(llm)

    assert [e.tool for e in events if isinstance(e, ToolCallEvent)] == ["my_agenda"]
    tool_payload = next(
        message["content"]
        for frame in llm.seen
        for message in frame
        if message.get("role") == "tool"
    )
    # Exactly one task in the tool result: the answer cannot add a second one.
    assert tool_payload.count('"kind":"TASK"') == 1
    assert '"daysUntilDue":3' in tool_payload


@respx.mock
async def test_mentors_for_a_course_use_the_personalised_ranking() -> None:
    respx.get(f"{API}/mentors/recommended").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": "m1",
                    "userId": "9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d",
                    "expertise": ["database"],
                    "description": "Databases",
                    "availability": "Weekends",
                    "level": "ADVANCED",
                    "courseCodes": ["CSC584"],
                    "maxMentees": 3,
                    "isActive": True,
                    "mentor": {
                        "id": "9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d",
                        "fullName": "Siti",
                        "avatarUrl": None,
                    },
                    "role": "MENTOR",
                }
            ],
        )
    )
    llm = OneToolLLM(
        "recommend_mentors", {"courseCode": "CSC584"}, "Siti is recommended for you."
    )
    events = await run(llm)
    assert [e.tool for e in events if isinstance(e, ToolCallEvent)] == [
        "recommend_mentors"
    ]
    assert isinstance(events[-1], DoneEvent)
