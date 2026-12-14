"""P3: private reads run inline, scope is the caller's, writes still stop."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx

from app.agent.loop import AgentLoop, TurnRequest
from app.agent.messages import DoneEvent, ErrorEvent, ToolCallEvent
from app.agent.tools import REGISTRY, Risk, ToolContext
from app.clients.personal import PersonalClient
from app.clients.studenthub import StudentHubClient
from app.llm.client import Completion, ToolCall

API = "http://api.test"
ME = "3f1c2b4a-5d6e-4f70-8a9b-0c1d2e3f4a5b"


class ScriptedLLM:
    def __init__(self, first: list[ToolCall], answer: str = "ok") -> None:
        self._first = first
        self._answer = answer
        self.calls = 0
        self.seen: list[list[dict[str, Any]]] = []

    def count_tokens(self, messages: list[dict[str, Any]]) -> int:
        return 100

    async def stream(
        self, messages: list[dict[str, Any]], **_: Any
    ) -> AsyncIterator[str | Completion]:
        self.seen.append(messages)
        self.calls += 1
        if self.calls == 1 and self._first:
            yield Completion(tool_calls=self._first)
            return
        yield self._answer
        yield Completion(text=self._answer)


async def run(llm: ScriptedLLM, token: str = "caller-jwt") -> list[Any]:  # noqa: S107
    async with httpx.AsyncClient() as http:
        base = StudentHubClient(http, API, 5.0)
        ctx = ToolContext(token=token, client=base, personal=PersonalClient(base))
        return [
            event
            async for event in AgentLoop(llm).run(
                TurnRequest(user_text="how many points do I have?", history=[]), ctx
            )
        ]


@respx.mock
async def test_private_read_runs_inline_and_is_fed_back() -> None:
    respx.get(f"{API}/users/me").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": ME,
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
                "points": 7,
                "updatedAt": "2026-01-14T08:00:00.000Z",
            },
        )
    )
    llm = ScriptedLLM(
        [ToolCall("c0", "my_profile", {}, "{}")],
        answer="You have 7 points.",
    )
    events = await run(llm)

    assert [e.tool for e in events if isinstance(e, ToolCallEvent)] == ["my_profile"]
    assert isinstance(events[-1], DoneEvent)
    tool_frames = [
        message
        for frame in llm.seen
        for message in frame
        if message.get("role") == "tool"
    ]
    assert any('"points":7' in (frame.get("content") or "") for frame in tool_frames)
    # The private identifiers were dropped before reaching the model.
    assert all(
        "aiman@student" not in (frame.get("content") or "") for frame in tool_frames
    )


@respx.mock
async def test_another_callers_token_is_the_only_scope() -> None:
    """The tool sends whatever bearer it was given; no id can point elsewhere."""
    route = respx.get(f"{API}/planner/agenda").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [],
                "meta": {
                    "from": "2026-11-16",
                    "to": "2026-12-23",
                    "total": 0,
                    "truncated": False,
                },
            },
        )
    )
    llm = ScriptedLLM([ToolCall("c0", "my_agenda", {}, "{}")], answer="Nothing due.")
    await run(llm, token="someone-elses-jwt")
    assert (
        route.calls.last.request.headers["authorization"] == "Bearer someone-elses-jwt"
    )
    assert "userId" not in route.calls.last.request.url.params


async def test_write_tool_still_never_executes_inline() -> None:
    """P3 adds reads only: a WRITE still stops the turn before any side effect."""
    ran: list[str] = []

    async def handler(_ctx: ToolContext, _args: dict[str, Any]) -> Any:
        ran.append("executed")
        return None

    from app.agent.base import Tool

    registry = dict(REGISTRY)
    registry["create_task"] = Tool(
        name="create_task",
        risk=Risk.WRITE,
        schema={"name": "create_task", "parameters": {"properties": {"title": {}}}},
        handler=handler,
        upstream="GET",
        path_template="/planner/tasks",
    )
    llm = ScriptedLLM([ToolCall("c0", "create_task", {"title": "x"}, "{}")])
    async with httpx.AsyncClient() as http:
        base = StudentHubClient(http, API, 5.0)
        ctx = ToolContext(token="t", client=base, personal=PersonalClient(base))
        events = [
            event
            async for event in AgentLoop(llm, registry=registry).run(
                TurnRequest(user_text="add a task", history=[]), ctx
            )
        ]
    assert ran == []
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].code == "FORBIDDEN"


async def test_p3_tools_all_earn_their_risk_class() -> None:
    for name in ("my_profile", "my_agenda", "my_notifications", "my_mentoring"):
        assert REGISTRY[name].risk is Risk.READ_PRIVATE
        assert REGISTRY[name].upstream == "GET"


@pytest.mark.parametrize("name", ["my_profile", "my_agenda", "my_notifications"])
def test_private_tools_are_never_public(name: str) -> None:
    assert REGISTRY[name].risk is not Risk.READ_PUBLIC
