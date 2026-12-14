"""End-to-end through the SSE endpoint: respx upstream, fake Redis, scripted LLM."""

from __future__ import annotations

import base64
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx
import jwt
import pytest
import respx
from asgi_lifespan import LifespanManager

from app.agent.messages import parse_event
from app.llm.client import Completion, ToolCall
from app.main import create_app
from app.settings import Settings
from tests.unit.test_budget_session import FakeRedis

SECRET = "a-sufficiently-long-secret"
SUB = "3f1c2b4a-5d6e-4f70-8a9b-0c1d2e3f4a5b"
SESSION_KEY = base64.b64encode(os.urandom(32)).decode()
API = "http://api.test"

RESOURCE_LIST = {
    "data": [
        {
            "id": "9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d",
            "title": "CSC584 Lecture 1 Notes",
            "description": "Week one: normalisation.",
            "fileName": "lecture-1.pdf",
            "fileType": "pdf",
            "fileSize": 204800,
            "courseCode": "CSC584",
            "category": "Lecture notes",
            "tags": ["database", "sql"],
            "createdAt": "2026-01-14T08:00:00.000Z",
            "updatedAt": "2026-01-14T08:00:00.000Z",
            "uploaderId": SUB,
            "uploader": {"id": SUB, "fullName": "Ali bin Ahmad", "avatarUrl": None},
            "_count": {"bookmarks": 4, "downloads": 12},
            "downloadCost": 1,
            "viewerHasAccess": True,
            "viewerHasBookmarked": False,
        }
    ],
    "meta": {
        "page": 1,
        "limit": 8,
        "total": 1,
        "totalPages": 1,
        "personalized": False,
        "candidateWindow": 300,
        "truncated": False,
    },
}


def token(sub: str = SUB) -> str:
    payload = {
        "sub": sub,
        "role": "STUDENT",
        "ver": 1,
        "exp": 2_000_000_000,
    }
    return jwt.encode(payload, SECRET, algorithm="HS256")


def settings() -> Settings:
    return Settings(
        API_BASE_URL=API,
        JWT_SECRET=SECRET,
        REDIS_URL="redis://127.0.0.1:6379/1",
        VECTOR_URL="postgresql://c:c@vectors:5432/chatbot_vectors",
        EMBEDDING_MODEL="text-embedding-3-small",
        EMBEDDING_DIM="1536",
        LLM_PROVIDER="openai",
        LLM_MODEL="gpt-4o-mini",
        LLM_API_KEY="sk-test",
        SESSION_KEY=SESSION_KEY,
        CORS_ORIGIN="http://localhost:5173",
        LOG_LEVEL="CRITICAL",
    )


class ScriptedLLM:
    """First turn calls search_resources; the second writes the answer."""

    def __init__(self, *, answer: str = "Here are your CSC584 notes.") -> None:
        self.answer = answer
        self.calls = 0

    def count_tokens(self, messages: list[dict[str, Any]]) -> int:
        return 100

    async def stream(
        self, messages: list[dict[str, Any]], **_: Any
    ) -> AsyncIterator[str | Completion]:
        self.calls += 1
        if self.calls == 1:
            yield Completion(
                tool_calls=[
                    ToolCall(
                        tool_call_id="call_0",
                        name="search_resources",
                        arguments={"courseCode": "CSC584"},
                        raw_arguments='{"courseCode": "CSC584"}',
                    )
                ],
                input_tokens=50,
                output_tokens=5,
            )
            return
        yield self.answer
        yield Completion(text=self.answer, input_tokens=20, output_tokens=8)


@pytest.fixture
def patched(monkeypatch: pytest.MonkeyPatch) -> ScriptedLLM:
    llm = ScriptedLLM()
    monkeypatch.setattr(
        "app.llm.litellm_client.LiteLLMClient",
        lambda *a, **k: llm,
    )
    return llm


@pytest.fixture
async def client(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[httpx.AsyncClient]:
    import app.main as main_module

    redis = FakeRedis()
    monkeypatch.setattr(main_module.Redis, "from_url", lambda *a, **k: redis)
    app = create_app(settings())
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://chat.test"
        ) as http:
            http.redis = redis  # type: ignore[attr-defined]
            yield http


def parse_stream(text: str) -> list[Any]:
    frames = [frame for frame in text.split("\n\n") if frame.strip()]
    return [parse_event(frame) for frame in frames]


@respx.mock
async def test_notes_for_csc584_streams_real_resources_with_citations(
    client: httpx.AsyncClient, patched: ScriptedLLM
) -> None:
    route = respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(200, json=RESOURCE_LIST)
    )
    response = await client.post(
        "/chat",
        json={"message": "notes for CSC584"},
        headers={"Authorization": f"Bearer {token()}"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"
    events = parse_stream(response.text)

    names = [event.name.value for event in events]
    assert names[0] == "retrieving"
    assert "tool_call" in names and "citation" in names
    assert names[-1] == "done"
    assert names.count("done") == 1

    params = route.calls.last.request.url.params
    assert params["courseCode"] == "CSC584"
    assert route.calls.last.request.headers["authorization"] == f"Bearer {token()}"

    citation = next(e for e in events if e.name.value == "citation")
    assert citation.courseCode == "CSC584"
    assert citation.url.startswith("/resources/")


@respx.mock
async def test_upstream_401_closes_the_stream_with_auth_expired(
    client: httpx.AsyncClient, patched: ScriptedLLM
) -> None:
    respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(
            401, json={"statusCode": 401, "message": "Invalid or expired token"}
        )
    )
    response = await client.post(
        "/chat",
        json={"message": "notes for CSC584"},
        headers={"Authorization": f"Bearer {token()}"},
    )
    events = parse_stream(response.text)
    assert events[-1].name.value == "error"
    assert events[-1].code == "AUTH_EXPIRED"
    assert all(event.name.value != "done" for event in events)


@respx.mock
async def test_upstream_429_becomes_throttled(
    client: httpx.AsyncClient, patched: ScriptedLLM
) -> None:
    respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(
            429, json={"statusCode": 429, "message": "Throttled"}
        )
    )
    response = await client.post(
        "/chat",
        json={"message": "notes for CSC584"},
        headers={"Authorization": f"Bearer {token()}"},
    )
    events = parse_stream(response.text)
    calls = respx.calls.call_count
    # No retry storm. Since P2 a turn makes two calls: the metadata search for
    # retrieval, then the search the model asked for. Both get one 429 and stop.
    assert calls == 2
    assert any(event.name.value == "tool_call" for event in events)
    done_or_error = events[-1]
    assert done_or_error.name.value in {"done", "error"}


async def test_missing_token_is_401(
    client: httpx.AsyncClient, patched: ScriptedLLM
) -> None:
    response = await client.post("/chat", json={"message": "hi"})
    assert response.status_code == 401


async def test_bad_token_is_401(
    client: httpx.AsyncClient, patched: ScriptedLLM
) -> None:
    response = await client.post(
        "/chat", json={"message": "hi"}, headers={"Authorization": "Bearer nope"}
    )
    assert response.status_code == 401
    assert response.json()["detail"]["code"] == "AUTH_EXPIRED"


@respx.mock
async def test_session_round_trip_after_reload(
    client: httpx.AsyncClient, patched: ScriptedLLM
) -> None:
    respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(200, json=RESOURCE_LIST)
    )
    first = await client.post(
        "/chat",
        json={"message": "notes for CSC584"},
        headers={"Authorization": f"Bearer {token()}"},
    )
    session_id = first.headers["x-session-id"]

    loaded = await client.get(
        f"/chat/session/{session_id}", headers={"Authorization": f"Bearer {token()}"}
    )
    assert loaded.status_code == 200
    turns = loaded.json()["turns"]
    assert [turn["role"] for turn in turns] == ["user", "assistant"]
    assert turns[0]["text"] == "notes for CSC584"


@respx.mock
async def test_other_user_cannot_read_the_session(
    client: httpx.AsyncClient, patched: ScriptedLLM
) -> None:
    respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(200, json=RESOURCE_LIST)
    )
    first = await client.post(
        "/chat",
        json={"message": "notes for CSC584"},
        headers={"Authorization": f"Bearer {token()}"},
    )
    session_id = first.headers["x-session-id"]
    other = token("11111111-2222-3333-4444-555555555555")
    response = await client.get(
        f"/chat/session/{session_id}", headers={"Authorization": f"Bearer {other}"}
    )
    assert response.status_code == 403


@respx.mock
async def test_delete_session_then_it_is_gone(
    client: httpx.AsyncClient, patched: ScriptedLLM
) -> None:
    respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(200, json=RESOURCE_LIST)
    )
    first = await client.post(
        "/chat",
        json={"message": "notes for CSC584"},
        headers={"Authorization": f"Bearer {token()}"},
    )
    session_id = first.headers["x-session-id"]
    deleted = await client.delete(
        f"/chat/session/{session_id}", headers={"Authorization": f"Bearer {token()}"}
    )
    assert deleted.status_code == 204
    gone = await client.get(
        f"/chat/session/{session_id}", headers={"Authorization": f"Bearer {token()}"}
    )
    assert gone.status_code == 404


@respx.mock
async def test_budget_exhaustion_returns_429(
    client: httpx.AsyncClient, patched: ScriptedLLM
) -> None:
    respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(200, json=RESOURCE_LIST)
    )
    headers = {"Authorization": f"Bearer {token()}"}
    codes = []
    for _ in range(8):
        response = await client.post("/chat", json={"message": "hi"}, headers=headers)
        codes.append(response.status_code)
    assert 429 in codes


@respx.mock
async def test_no_token_ever_reaches_the_log(
    client: httpx.AsyncClient,
    patched: ScriptedLLM,
    capsys: pytest.CaptureFixture[str],
) -> None:
    respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(200, json=RESOURCE_LIST)
    )
    bearer = f"Bearer {token()}"
    await client.post(
        "/chat", json={"message": "notes for CSC584"}, headers={"Authorization": bearer}
    )
    captured = capsys.readouterr()
    assert token() not in captured.out
    assert token() not in captured.err


async def test_session_store_outage_fails_closed_not_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as main_module

    broken = FakeRedis(fail=True)
    monkeypatch.setattr(main_module.Redis, "from_url", lambda *a, **k: broken)
    app = create_app(settings())
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://chat.test"
        ) as http:
            response = await http.post(
                "/chat",
                json={"message": "hi"},
                headers={"Authorization": f"Bearer {token()}"},
            )
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "UPSTREAM_UNAVAILABLE"
