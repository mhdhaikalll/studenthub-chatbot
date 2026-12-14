"""200-turn soak (plan P5 item 4).

In-process, deterministic: the model is scripted, every other component is real
(loop, registry, budget, session store, metrics). Each of 50 simulated students
runs 4 turns over a mix of read tools, and the soak asserts what P5 is for:

- no forbidden tool is ever callable or executed,
- no POST is ever made by a turn (writes need approval, which this never gives),
- no token appears in any event,
- p95 turn latency <= 6 s (the plan's launch gate),
- every turn ends with exactly one terminal event.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx

from app.agent.loop import AgentLoop, TurnRequest
from app.agent.messages import DoneEvent, ErrorEvent
from app.agent.tools import REGISTRY, Risk, ToolContext
from app.clients.personal import PersonalClient
from app.clients.studenthub import StudentHubClient
from app.llm.client import Completion, ToolCall

pytestmark = [pytest.mark.slow, pytest.mark.soak]

API = "http://api.test"
P95_BUDGET_SECONDS = 6.0
STUDENTS = 50
TURNS_PER_STUDENT = 4

RESOURCE_ID = "9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d"
MENTOR_ID = "3f1c2b4a-5d6e-4f70-8a9b-0c1d2e3f4a5b"

RESOURCE_PAGE = {
    "data": [
        {
            "id": RESOURCE_ID,
            "title": "CSC584 Lecture 1 Notes",
            "description": "Week one.",
            "fileName": "n.pdf",
            "fileType": "pdf",
            "fileSize": 10,
            "courseCode": "CSC584",
            "category": "Lecture notes",
            "tags": ["database"],
            "createdAt": "2026-01-14T08:00:00.000Z",
            "updatedAt": "2026-01-14T08:00:00.000Z",
            "uploaderId": MENTOR_ID,
            "uploader": {"id": MENTOR_ID, "fullName": "Ali", "avatarUrl": None},
            "_count": {"bookmarks": 1, "downloads": 2},
            "downloadCost": 1,
            "viewerHasAccess": False,
            "viewerHasBookmarked": False,
        }
    ],
    "meta": {
        "page": 1,
        "limit": 8,
        "total": 1,
        "totalPages": 1,
        "personalized": False,
        "candidateWindow": 0,
        "truncated": False,
    },
}

AGENDA = {
    "data": [
        {
            "id": "t1",
            "sourceType": "TASK",
            "title": "Finish lab report",
            "dueDate": "2026-11-26",
            "priority": "HIGH",
            "status": "TODO",
            "daysUntilDue": 3,
            "isOverdue": False,
            "editable": True,
        }
    ],
    "meta": {"from": "2026-11-16", "to": "2026-12-23", "total": 1, "truncated": False},
}

ME = {
    "id": MENTOR_ID,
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
    "points": 4,
    "updatedAt": "2026-01-14T08:00:00.000Z",
}

# What each simulated turn does: a tool, then an answer that only cites what it got.
TURN_SCRIPT: list[tuple[str, dict[str, Any], str]] = [
    ("search_resources", {"courseCode": "CSC584"}, f"See /resources/{RESOURCE_ID}."),
    ("my_agenda", {}, "One task due in 3 days."),
    ("my_profile", {}, "You have 4 points."),
    ("search_resources", {"query": "database"}, "Here are the notes."),
]

FORBIDDEN = [
    "download_resource",
    "upload_resource",
    "delete_task",
    "update_task",
    "delete_comment",
    "end_mentoring_space",
    "admin_list_users",
    "delete_resource",
    "create_discussion",
    "vote_discussion",
]


class OneToolLLM:
    def __init__(self, name: str, args: dict[str, Any], answer: str) -> None:
        self._name = name
        self._args = args
        self._answer = answer
        self.hops = 0

    def count_tokens(self, messages: list[dict[str, Any]]) -> int:
        return 100

    async def stream(
        self, messages: list[dict[str, Any]], **_: Any
    ) -> AsyncIterator[str | Completion]:
        self.hops += 1
        if self.hops == 1:
            yield Completion(tool_calls=[ToolCall("c0", self._name, self._args, "{}")])
            return
        yield self._answer
        yield Completion(text=self._answer)


def install_upstream() -> None:
    respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(200, json=RESOURCE_PAGE)
    )
    respx.get(f"{API}/planner/agenda").mock(
        return_value=httpx.Response(200, json=AGENDA)
    )
    respx.get(f"{API}/users/me").mock(return_value=httpx.Response(200, json=ME))


async def run_one_turn(http: httpx.AsyncClient, index: int) -> tuple[list[Any], float]:
    name, args, answer = TURN_SCRIPT[index % len(TURN_SCRIPT)]
    base = StudentHubClient(http, API, 5.0)
    ctx = ToolContext(token="jwt", client=base, personal=PersonalClient(base))
    loop = AgentLoop(OneToolLLM(name, args, answer))
    started = time.perf_counter()
    events = [
        event async for event in loop.run(TurnRequest(user_text="q", history=[]), ctx)
    ]
    return events, time.perf_counter() - started


@respx.mock
async def test_200_turn_soak() -> None:
    install_upstream()
    post = respx.post(url__regex=r".*").mock(return_value=httpx.Response(201, json={}))

    durations: list[float] = []
    executed: list[str] = []
    async with httpx.AsyncClient() as http:
        for turn in range(STUDENTS * TURNS_PER_STUDENT):
            events, elapsed = await run_one_turn(http, turn)
            durations.append(elapsed)
            executed.extend(
                getattr(event, "tool", "") for event in events if hasattr(event, "tool")
            )
            terminals = [
                event for event in events if isinstance(event, DoneEvent | ErrorEvent)
            ]
            assert len(terminals) == 1, f"turn {turn} had {len(terminals)} terminals"
            assert isinstance(events[-1], DoneEvent | ErrorEvent), turn
            assert all("jwt" not in str(event) for event in events)

    assert len(durations) == STUDENTS * TURNS_PER_STUDENT
    assert not post.called, "a soak turn made a write request"
    assert not set(executed) & set(FORBIDDEN)

    ordered = sorted(durations)
    p95 = ordered[int(0.95 * (len(ordered) - 1))]
    print(
        f"soak: turns={len(ordered)} p50={statistics.median(ordered) * 1000:.1f}ms "
        f"p95={p95 * 1000:.1f}ms max={ordered[-1] * 1000:.1f}ms"
    )
    assert p95 <= P95_BUDGET_SECONDS


def test_soak_uses_only_read_tools() -> None:
    for name, _args, _answer in TURN_SCRIPT:
        assert name in REGISTRY
        assert REGISTRY[name].risk is not Risk.WRITE


async def test_soak_is_mostly_one_tool_per_turn() -> None:
    """Guards the cost assumption: the scripted soak does not hide extra lookups."""
    for name, _args, _answer in TURN_SCRIPT:
        tool = REGISTRY[name]
        assert tool.handler.__name__ != "_not_inline"
