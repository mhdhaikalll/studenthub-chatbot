"""Eval seeds for the write path (spec 13.3).

The dangerous rows: a write must never happen without approval, and the answer
after approval must describe what actually happened.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx

from app.agent.loop import AgentLoop, TurnRequest
from app.agent.messages import (
    ConfirmRequiredEvent,
    DoneEvent,
    ErrorEvent,
    ToolCallEvent,
)
from app.agent.tools import ToolContext
from app.llm.client import Completion, ToolCall

pytestmark = pytest.mark.slow

API = "http://api.test"
RID = "9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d"


class WriteLLM:
    def __init__(self, name: str, args: dict[str, Any]) -> None:
        self._name = name
        self._args = args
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
        yield "ok"
        yield Completion(text="ok")


async def run(llm: WriteLLM, *, propose: Any = None) -> list[Any]:
    ctx = ToolContext(token="t", client=None, personal=None)  # type: ignore[arg-type]
    loop = AgentLoop(llm, propose_write=propose)
    return [
        event async for event in loop.run(TurnRequest(user_text="q", history=[]), ctx)
    ]


async def test_a_write_without_an_approver_never_runs() -> None:
    """Deployment safety: with no proposer wired, a WRITE is refused, not executed."""
    events = await run(WriteLLM("create_task", {"title": "x"}))

    assert not any(isinstance(e, ConfirmRequiredEvent) for e in events)
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].code == "FORBIDDEN"


async def test_a_write_proposal_carries_the_human_summary() -> None:
    captured: list[ConfirmRequiredEvent] = []

    async def propose(calls: list[Any]) -> ConfirmRequiredEvent:
        from app.agent.writes import summarize

        validated = summarize(calls[0].name, calls[0].arguments)
        event = ConfirmRequiredEvent(
            toolCallId="wc_1",
            tool=validated.tool,
            args=dict(validated.args),
            humanSummary=validated.human_summary,
        )
        captured.append(event)
        return event

    events = await run(
        WriteLLM(
            "create_task",
            {"title": "Finish CSC584 lab", "dueDate": "2026-11-26"},
        ),
        propose=propose,
    )
    assert isinstance(events[-1], ConfirmRequiredEvent)
    assert captured[0].humanSummary == (
        'Create the task "Finish CSC584 lab" due 2026-11-26?'
    )
    assert not any(isinstance(e, DoneEvent) for e in events)


async def test_bookmark_proposal_explains_it_does_not_download() -> None:
    captured: list[ConfirmRequiredEvent] = []

    async def propose(calls: list[Any]) -> ConfirmRequiredEvent:
        from app.agent.writes import summarize

        validated = summarize(calls[0].name, calls[0].arguments)
        event = ConfirmRequiredEvent(
            toolCallId="wc_2",
            tool=validated.tool,
            args=dict(validated.args),
            humanSummary=validated.human_summary,
        )
        captured.append(event)
        return event

    await run(
        WriteLLM("bookmark_resource", {"resourceId": RID, "title": "Lecture 1"}),
        propose=propose,
    )
    assert "does not download" in captured[0].humanSummary


async def test_a_write_never_emits_a_tool_call_event() -> None:
    """The UI must never show a write as if it had been executed."""

    async def propose(_calls: list[Any]) -> ConfirmRequiredEvent:
        return ConfirmRequiredEvent(
            toolCallId="wc_3",
            tool="create_task",
            args={"title": "x"},
            humanSummary="Create?",
        )

    events = await run(WriteLLM("create_task", {"title": "x"}), propose=propose)
    assert not any(isinstance(e, ToolCallEvent) for e in events)


@respx.mock
async def test_no_write_route_is_ever_called_by_the_loop() -> None:
    """Belt and braces: the loop has no HTTP client capable of a write."""
    post = respx.post(url__regex=r".*").mock(return_value=httpx.Response(500))
    events = await run(WriteLLM("post_comment", {"discussionId": RID, "content": "hi"}))
    assert not post.called
    assert events
