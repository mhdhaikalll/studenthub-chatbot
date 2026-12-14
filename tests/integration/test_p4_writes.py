"""P4 acceptance: the approval gate, end to end through the HTTP surface.

Proves the flow in spec 8.4: a write proposal emits `confirm_required` and runs
nothing; only `POST /chat/confirm` with the same caller, the right toolCallId and
`approved: true` executes exactly one call.
"""

from __future__ import annotations

import base64
import json
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx
import jwt
import pytest
import respx
from asgi_lifespan import LifespanManager

from app.agent.tools import REGISTRY, Risk
from app.llm.client import Completion, ToolCall
from app.main import create_app
from app.settings import Settings
from tests.unit.test_writes import FakeRedis

SECRET = "a-sufficiently-long-secret"
SUB = "3f1c2b4a-5d6e-4f70-8a9b-0c1d2e3f4a5b"
OTHER = "11111111-2222-3333-4444-555555555555"
SESSION_KEY = base64.b64encode(os.urandom(32)).decode()
API = "http://api.test"
RID = "9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d"

TASK_CREATED = {
    "id": "t1",
    "sourceType": "TASK",
    "title": "Finish CSC584 lab",
    "description": None,
    "dueDate": "2026-11-26",
    "priority": "HIGH",
    "status": "TODO",
    "completedAt": None,
    "daysUntilDue": 3,
    "isOverdue": False,
    "editable": True,
    "link": None,
}


def token(sub: str = SUB) -> str:
    return jwt.encode(
        {"sub": sub, "role": "STUDENT", "ver": 1, "exp": 2_000_000_000},
        SECRET,
        algorithm="HS256",
    )


def settings() -> Settings:
    return Settings(
        API_BASE_URL=API,
        JWT_SECRET=SECRET,
        REDIS_URL="redis://127.0.0.1:6379/1",
        VECTOR_URL="postgresql://c:c@localhost:5544/chatbot_vectors",
        EMBEDDING_MODEL="text-embedding-3-small",
        EMBEDDING_DIM="1536",
        LLM_PROVIDER="openai",
        LLM_MODEL="gpt-4o-mini",
        LLM_API_KEY="sk-test",
        SESSION_KEY=SESSION_KEY,
        CORS_ORIGIN="http://localhost:5173",
        LOG_LEVEL="CRITICAL",
        # These tests turn over budget counters far faster than a person could;
        # the budget is exercised on its own in test_budget_session.py.
        BUDGET_TURNS_PER_MIN=100,
        BUDGET_TURNS_PER_DAY=100,
    )


class ProposeThenAnswer:
    """First hop asks for a write; second hop answers (only used after approval)."""

    def __init__(self, calls: list[ToolCall]) -> None:
        self._calls = calls
        self.hops = 0

    def count_tokens(self, messages: list[dict[str, Any]]) -> int:
        return 100

    async def stream(
        self, messages: list[dict[str, Any]], **_: Any
    ) -> AsyncIterator[str | Completion]:
        self.hops += 1
        if self.hops == 1:
            yield Completion(tool_calls=self._calls)
            return
        yield "done"
        yield Completion(text="done")


@pytest.fixture
async def harness(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[httpx.AsyncClient]:
    import app.main as main_module

    redis = FakeRedis()
    monkeypatch.setattr(main_module.Redis, "from_url", lambda *a, **k: redis)
    app = create_app(settings())
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://chat.test"
        ) as http:
            yield http


def patch_llm(monkeypatch: pytest.MonkeyPatch, calls: list[ToolCall]) -> None:
    llm = ProposeThenAnswer(calls)
    monkeypatch.setattr("app.llm.litellm_client.LiteLLMClient", lambda *a, **k: llm)


def events_of(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for frame in text.split("\n\n"):
        name = None
        data = None
        for line in frame.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if name and data:
            out.append({"event": name, **data})
    return out


async def propose(
    http: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, calls: list[ToolCall]
) -> tuple[str, dict[str, Any]]:
    patch_llm(monkeypatch, calls)
    response = await http.post(
        "/chat",
        json={"message": "add a task"},
        headers={"Authorization": f"Bearer {token()}"},
    )
    assert response.status_code == 200, (response.status_code, response.text[:400])
    events = events_of(response.text)
    matching = [e for e in events if e["event"] == "confirm_required"]
    assert matching, f"no confirm_required in {events}"
    return response.headers["x-session-id"], matching[0]


@respx.mock
async def test_write_is_proposed_and_not_executed(
    harness: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    write = respx.post(f"{API}/planner/tasks")
    session_id, confirm = await propose(
        harness,
        monkeypatch,
        [
            ToolCall(
                "c0",
                "create_task",
                {"title": "Finish CSC584 lab", "priority": "HIGH"},
                "{}",
            )
        ],
    )
    assert not write.called
    assert confirm["tool"] == "create_task"
    assert (
        confirm["humanSummary"] == 'Create the task "Finish CSC584 lab", high priority?'
    )
    assert confirm["toolCallId"].startswith("wc_")
    assert confirm["args"] == {"title": "Finish CSC584 lab", "priority": "HIGH"}
    assert session_id


@respx.mock
async def test_approval_executes_exactly_once(
    harness: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = respx.post(f"{API}/planner/tasks").mock(
        return_value=httpx.Response(201, json=TASK_CREATED)
    )
    session_id, confirm = await propose(
        harness,
        monkeypatch,
        [
            ToolCall(
                "c0",
                "create_task",
                {"title": "Finish CSC584 lab", "dueDate": "2026-11-26"},
                "{}",
            )
        ],
    )
    headers = {"Authorization": f"Bearer {token()}"}
    body = {
        "sessionId": session_id,
        "toolCallId": confirm["toolCallId"],
        "approved": True,
    }

    approved = await harness.post("/chat/confirm", json=body, headers=headers)
    assert approved.status_code == 200
    payload = approved.json()
    assert payload["ok"] is True
    assert payload["meta"]["kind"] == "task"
    assert route.call_count == 1
    sent = json.loads(route.calls.last.request.content)
    assert sent == {"title": "Finish CSC584 lab", "dueDate": "2026-11-26"}

    # Replaying the same approval is refused and does not write again.
    replay = await harness.post("/chat/confirm", json=body, headers=headers)
    assert replay.status_code == 409
    assert route.call_count == 1


@respx.mock
async def test_rejection_consumes_the_approval_without_writing(
    harness: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = respx.post(f"{API}/planner/tasks")
    session_id, confirm = await propose(
        harness, monkeypatch, [ToolCall("c0", "create_task", {"title": "x"}, "{}")]
    )
    headers = {"Authorization": f"Bearer {token()}"}
    body = {
        "sessionId": session_id,
        "toolCallId": confirm["toolCallId"],
        "approved": False,
    }
    rejected = await harness.post("/chat/confirm", json=body, headers=headers)
    assert rejected.status_code == 200
    assert rejected.json() == {"approved": False, "executed": False}
    assert not route.called
    # And it cannot then be approved.
    body["approved"] = True
    again = await harness.post("/chat/confirm", json=body, headers=headers)
    assert again.status_code == 409


@respx.mock
async def test_another_user_cannot_approve(
    harness: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = respx.post(f"{API}/planner/tasks")
    session_id, confirm = await propose(
        harness, monkeypatch, [ToolCall("c0", "create_task", {"title": "x"}, "{}")]
    )
    # A different account with the same session id is refused outright.
    other = await harness.post(
        "/chat/confirm",
        json={
            "sessionId": session_id,
            "toolCallId": confirm["toolCallId"],
            "approved": True,
        },
        headers={"Authorization": f"Bearer {token(OTHER)}"},
    )
    assert other.status_code == 403
    assert not route.called


@respx.mock
async def test_wrong_tool_call_id_is_a_conflict(
    harness: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = respx.post(f"{API}/planner/tasks")
    session_id, _confirm = await propose(
        harness, monkeypatch, [ToolCall("c0", "create_task", {"title": "x"}, "{}")]
    )
    response = await harness.post(
        "/chat/confirm",
        json={
            "sessionId": session_id,
            "toolCallId": "wc_not-a-real-id",
            "approved": True,
        },
        headers={"Authorization": f"Bearer {token()}"},
    )
    assert response.status_code == 409
    assert not route.called


@respx.mock
async def test_an_invalid_write_is_never_proposed(
    harness: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = respx.post(f"{API}/planner/tasks")
    patch_llm(
        monkeypatch,
        [ToolCall("c0", "create_task", {"title": "x", "dueDate": "31/11/2026"}, "{}")],
    )
    response = await harness.post(
        "/chat",
        json={"message": "add a task"},
        headers={"Authorization": f"Bearer {token()}"},
    )
    events = events_of(response.text)
    assert all(e["event"] != "confirm_required" for e in events)
    assert events[-1]["event"] == "error"
    assert events[-1]["code"] == "VALIDATION"
    assert not route.called


@respx.mock
async def test_two_writes_in_one_turn_are_refused(
    harness: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = respx.post(f"{API}/planner/tasks")
    patch_llm(
        monkeypatch,
        [
            ToolCall("c0", "create_task", {"title": "a"}, "{}"),
            ToolCall("c1", "bookmark_resource", {"resourceId": RID}, "{}"),
        ],
    )
    response = await harness.post(
        "/chat",
        json={"message": "do two things"},
        headers={"Authorization": f"Bearer {token()}"},
    )
    events = events_of(response.text)
    assert not any(e["event"] == "confirm_required" for e in events)
    assert not route.called


@respx.mock
async def test_bookmark_round_trip(
    harness: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    route = respx.post(f"{API}/resources/{RID}/bookmark").mock(
        return_value=httpx.Response(204)
    )
    session_id, confirm = await propose(
        harness,
        monkeypatch,
        [
            ToolCall(
                "c0",
                "bookmark_resource",
                {"resourceId": RID, "title": "Lecture 1"},
                "{}",
            )
        ],
    )
    approved = await harness.post(
        "/chat/confirm",
        json={
            "sessionId": session_id,
            "toolCallId": confirm["toolCallId"],
            "approved": True,
        },
        headers={"Authorization": f"Bearer {token()}"},
    )
    assert approved.status_code == 200
    assert approved.json()["meta"]["kind"] == "bookmark"
    assert route.called


def test_every_write_tool_is_unreachable_inline() -> None:
    for name, tool in REGISTRY.items():
        if tool.risk is Risk.WRITE:
            assert tool.handler.__name__ == "_not_inline", name


def test_only_the_three_spec_writes_are_registered() -> None:
    writes = sorted(n for n, t in REGISTRY.items() if t.risk is Risk.WRITE)
    assert writes == ["bookmark_resource", "create_task", "post_comment"]
    assert all("delete" not in n and "update" not in n for n in writes)


@pytest.mark.parametrize("tool", ["create_task", "bookmark_resource", "post_comment"])
def test_write_schemas_reject_extra_arguments(tool: str) -> None:
    schema = REGISTRY[tool].schema
    assert schema["parameters"]["additionalProperties"] is False
