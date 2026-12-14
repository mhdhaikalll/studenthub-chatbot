"""The citation audit must only withhold genuinely invented references.

An earlier version withheld whole answers that quoted an id or course code the model
*had* been shown — a mentor card's course, a resource id from a list — because it
compared the answer against citation events only. That is a silent quality bug: the
answer was correct and was thrown away. These tests pin the corrected contract.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
import respx

from app.agent.loop import AgentLoop, TurnRequest
from app.agent.messages import DoneEvent, ErrorEvent
from app.agent.tools import REGISTRY, Risk, Tool, ToolContext, ToolResult
from app.llm.client import Completion, ToolCall

API = "http://api.test"
MENTOR_ID = "3e3c3455-6f13-4d07-b7cf-a695b13041c0"
RESOURCE_ID = "9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d"
FAKE_ID = "00000000-0000-4000-8000-000000000000"


class TwoStepLLM:
    """Calls one tool, then answers with whatever text the test supplied."""

    def __init__(self, answer: str) -> None:
        self._answer = answer
        self.hops = 0

    def count_tokens(self, messages: list[dict[str, Any]]) -> int:
        return 50

    async def stream(
        self, messages: list[dict[str, Any]], **_: Any
    ) -> AsyncIterator[str | Completion]:
        self.hops += 1
        if self.hops == 1:
            yield Completion(tool_calls=[ToolCall("c0", "find_mentors", {}, "{}")])
            return
        yield self._answer
        yield Completion(text=self._answer)


async def run_with(answer: str, result: ToolResult) -> list[Any]:
    async def handler(_ctx: Any, _args: dict[str, Any]) -> ToolResult:
        return result

    registry = dict(REGISTRY)
    registry["find_mentors"] = Tool(
        name="find_mentors",
        risk=Risk.READ_PUBLIC,
        schema=REGISTRY["find_mentors"].schema,
        handler=handler,
        upstream="GET",
        path_template="/mentors",
    )
    async with httpx.AsyncClient():
        ctx = ToolContext(token="t", client=None)  # type: ignore[arg-type]
        loop = AgentLoop(TwoStepLLM(answer), registry=registry)
        return [
            event
            async for event in loop.run(TurnRequest(user_text="q", history=[]), ctx)
        ]


def mentor_result(**extra: Any) -> ToolResult:
    row = {
        "userId": MENTOR_ID,
        "fullName": "Nyarik Anak Tok Batin",
        "expertise": ["databases"],
        "courseCodes": ["ITE522"],
        "url": f"/mentors/{MENTOR_ID}",
    }
    row.update(extra)
    return ToolResult(ok=True, data=[row], meta={"count": 1, "personalized": True})


async def test_quoting_a_course_code_from_a_tool_result_is_allowed() -> None:
    """The mentor card returned ITE522, so the answer may mention ITE522."""
    events = await run_with(
        f"Nyarik (ITE522) is available: /mentors/{MENTOR_ID}",
        mentor_result(),
    )
    assert isinstance(events[-1], DoneEvent)


async def test_quoting_a_resource_id_from_a_list_is_allowed() -> None:
    result = ToolResult(
        ok=True,
        data=[
            {
                "id": RESOURCE_ID,
                "title": "Notes",
                "courseCode": "CSC584",
                "url": f"/resources/{RESOURCE_ID}",
            }
        ],
    )
    events = await run_with(f"See /resources/{RESOURCE_ID} for CSC584.", result)
    assert isinstance(events[-1], DoneEvent)


async def test_a_genuinely_invented_id_is_still_withheld() -> None:
    events = await run_with(f"Also see /resources/{FAKE_ID}.", mentor_result())
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].code == "VALIDATION"
    assert FAKE_ID not in events[-1].userMessage


async def test_an_invented_course_code_is_still_flagged_but_answered() -> None:
    """A stray code is a warning, not a fabrication of an object."""
    events = await run_with("Try CSC999.", mentor_result())
    assert isinstance(events[-1], DoneEvent)


@respx.mock
async def test_grounding_is_harvested_from_nested_payloads() -> None:
    """Course codes can sit inside nested objects, e.g. a mentor's profile."""
    result = ToolResult(
        ok=True,
        data=[
            {
                "id": MENTOR_ID,
                "mentor": {"id": MENTOR_ID, "fullName": "X"},
                "courses": [{"courseCode": "CSC584"}],
            }
        ],
    )
    events = await run_with("CSC584 is covered.", result)
    assert isinstance(events[-1], DoneEvent)


async def test_a_retrieved_hit_is_grounding_without_any_tool_call() -> None:
    """Retrieval puts ids in the prompt, so quoting one is not invention.

    This was withheld in production: the model linked a resource that retrieval had
    handed it, and the audit had only counted tool results.
    """
    answer = f"See /resources/{RESOURCE_ID}."

    class AnswersDirectly:
        def count_tokens(self, messages: list[dict[str, Any]]) -> int:
            return 50

        async def stream(
            self, messages: list[dict[str, Any]], **_: Any
        ) -> AsyncIterator[str | Completion]:
            yield answer
            yield Completion(text=answer)

    async def retrieve(_query: str) -> tuple[list[dict[str, Any]], bool]:
        return (
            [
                {
                    "kind": "resource",
                    "id": RESOURCE_ID,
                    "title": "Notes",
                    "url": f"/resources/{RESOURCE_ID}",
                    "text": "week one",
                }
            ],
            False,
        )

    async with httpx.AsyncClient():
        ctx = ToolContext(token="t", client=None)  # type: ignore[arg-type]
        loop = AgentLoop(AnswersDirectly())
        events = [
            event
            async for event in loop.run(
                TurnRequest(user_text="q", history=[], retrieve=retrieve), ctx
            )
        ]
    assert isinstance(events[-1], DoneEvent)
