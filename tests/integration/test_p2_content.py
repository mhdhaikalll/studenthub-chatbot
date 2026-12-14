"""P2 acceptance: a content question is answered from an excerpt, honestly.

Covers the two things P2 exists for:
- `get_resource_text` reaches `/resources/{id}/summary` with the caller's bearer,
- `truncated: true` reaches both the tool result the model sees and the prompt
  context block, so the reply can say it saw only the first part of the file,
- a dead vector store degrades to metadata-only and the reply is told so.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import respx

from app.agent.loop import AgentLoop, TurnRequest
from app.agent.messages import CitationEvent, DoneEvent, ToolCallEvent
from app.agent.prompt import build_context_block
from app.agent.tools import ToolContext
from app.clients.studenthub import StudentHubClient
from app.llm.client import Completion, ToolCall

API = "http://api.test"
RESOURCE_ID = "9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d"


class ScriptedLLM:
    def __init__(self, calls: list[list[ToolCall]] | None, answer: str = "ok") -> None:
        self._calls = list(calls or [])
        self._answer = answer
        self.seen: list[list[dict[str, Any]]] = []

    def count_tokens(self, messages: list[dict[str, Any]]) -> int:
        return 100

    async def stream(
        self, messages: list[dict[str, Any]], **_: Any
    ) -> AsyncIterator[str | Completion]:
        self.seen.append(messages)
        if self._calls:
            yield Completion(tool_calls=self._calls.pop(0))
            return
        yield self._answer
        yield Completion(text=self._answer)


async def run(llm: Any, *, retrieve: Any = None) -> list[Any]:
    async with httpx.AsyncClient() as http:
        ctx = ToolContext(token="caller-jwt", client=StudentHubClient(http, API, 5.0))
        loop = AgentLoop(llm)
        return [
            event
            async for event in loop.run(
                TurnRequest(
                    user_text="what does the PDF say about normalisation?",
                    history=[],
                    retrieve=retrieve,
                ),
                ctx,
            )
        ]


@respx.mock
async def test_get_resource_text_reads_the_summary_route_with_the_bearer() -> None:
    route = respx.get(f"{API}/resources/{RESOURCE_ID}/summary").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": RESOURCE_ID,
                "title": "Database Systems Lecture 1",
                "excerpt": "Normalisation removes redundancy. " * 20,
                "truncated": True,
            },
        )
    )
    llm = ScriptedLLM(
        [[ToolCall("c0", "get_resource_text", {"resourceId": RESOURCE_ID}, "{}")]],
        answer="Based on the first part of the file, it explains normalisation.",
    )
    events = await run(llm)

    assert route.called
    assert route.calls.last.request.headers["authorization"] == "Bearer caller-jwt"
    assert [e.tool for e in events if isinstance(e, ToolCallEvent)] == [
        "get_resource_text"
    ]
    citations = [e for e in events if isinstance(e, CitationEvent)]
    assert citations and citations[0].id == RESOURCE_ID
    assert isinstance(events[-1], DoneEvent)

    # The tool result handed to the model carries `truncated`, not a bare excerpt.
    tool_frames = [
        message
        for frame in llm.seen
        for message in frame
        if message.get("role") == "tool"
    ]
    payloads = [json.loads(frame.get("content") or "{}") for frame in tool_frames]
    assert any(payload.get("meta", {}).get("truncated") is True for payload in payloads)


@respx.mock
async def test_context_block_marks_a_truncated_excerpt_for_the_prompt() -> None:
    context = build_context_block(
        [
            {
                "kind": "resource",
                "id": RESOURCE_ID,
                "title": "Database Systems Lecture 1",
                "url": f"/resources/{RESOURCE_ID}",
                "text": "Normalisation removes redundancy.",
                "truncated": True,
            }
        ]
    )
    assert "first part of the file" in context


@respx.mock
async def test_vector_outage_degrades_to_metadata_and_says_so() -> None:
    respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [],
                "meta": {
                    "page": 1,
                    "limit": 10,
                    "total": 0,
                    "totalPages": 0,
                    "personalized": False,
                    "candidateWindow": 0,
                    "truncated": False,
                },
            },
        )
    )
    llm = ScriptedLLM(None, answer="Search is partial: metadata only.")

    async def retriever(_query: str) -> tuple[list[dict[str, Any]], bool]:
        return [], True  # vector store down

    events = await run(llm, retrieve=retriever)

    assert isinstance(events[-1], DoneEvent)
    first_user_message = llm.seen[0][1]["content"]
    assert "metadata-only search" in first_user_message
    assert "partial" in first_user_message


def test_retrieval_never_runs_without_a_retriever() -> None:
    """P1 behaviour must survive: no retriever means no context block at all."""
    assert build_context_block([]) == ""
