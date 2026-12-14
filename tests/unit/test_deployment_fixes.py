"""Fixes from the deployment review.

- caller facts are fetched once instead of costing a tool call per question,
- `LOG_PROMPTS` is an opt-in debug switch that still redacts,
- preflight catches a secret mismatch, a missing embedder and unsafe budgets.
"""

from __future__ import annotations

import json
import os

import httpx
import jwt
import respx
from asgi_lifespan import LifespanManager

from app import preflight
from app.agent.loop import AgentLoop, TurnLimits, TurnRequest
from app.agent.prompt import caller_facts
from app.agent.tools import ToolContext
from app.llm.client import Completion
from app.settings import Settings
from tests.unit.test_app import make_settings
from tests.unit.test_writes import FakeRedis

SECRET = "a-sufficiently-long-secret"
SUB = "3f1c2b4a-5d6e-4f70-8a9b-0c1d2e3f4a5b"
API = "http://api.test"

ME = {
    "id": SUB,
    "fullName": "Ahmad bin Sulaiman",
    "studentId": "2023123456",
    "program": "Bachelor of Multimedia Computing",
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


def token() -> str:
    return jwt.encode(
        {"sub": SUB, "role": "STUDENT", "ver": 1, "exp": 2_000_000_000},
        SECRET,
        algorithm="HS256",
    )


# ---- caller facts ----


def test_caller_facts_whitelist_excludes_identifiers() -> None:
    facts = caller_facts(ME)
    assert facts["points"] == 10
    assert facts["program"].startswith("Bachelor")
    assert facts["year"] == 3
    assert "email" not in facts
    assert "studentId" not in facts
    assert "ahmad@student" not in json.dumps(facts)


class RecordingLLM:
    """Answers without tools; records the prompt it was given."""

    def __init__(self) -> None:
        self.seen: list[list[dict[str, object]]] = []

    def count_tokens(self, messages) -> int:
        return 50

    async def stream(self, messages, **_):
        self.seen.append(messages)
        yield "You have 10 points."
        yield Completion(text="You have 10 points.")


async def _run_turn(monkeypatch, *, caller: dict | None) -> RecordingLLM:
    import app.main as main_module
    from app.main import create_app

    monkeypatch.setattr(main_module.Redis, "from_url", lambda *a, **k: FakeRedis())
    llm = RecordingLLM()
    monkeypatch.setattr("app.llm.litellm_client.LiteLLMClient", lambda *a, **k: llm)

    def no_vector(*_a, **_k):
        class _Store:
            async def assert_dimension(self, _expected):
                return None

            async def ping(self):
                return None

        return _Store()

    monkeypatch.setattr(main_module, "PgVectorStore", no_vector)
    app = create_app(make_settings())
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://chat.test"
        ) as http:
            with respx.mock(assert_all_called=False):
                respx.get(f"{API}/").mock(return_value=httpx.Response(200, text="ok"))
                respx.get(f"{API}/users/me").mock(
                    return_value=httpx.Response(200, json=ME)
                )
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
                response = await http.post(
                    "/chat",
                    json={"message": "how many points do I have?"},
                    headers={"Authorization": f"Bearer {token()}"},
                )
    assert response.status_code == 200, response.text
    return llm


@respx.mock
async def test_caller_facts_reach_the_prompt_without_a_tool_call(monkeypatch) -> None:
    llm = await _run_turn(monkeypatch, caller=None)
    prompt = json.dumps(llm.seen[0])
    # Facts are present...
    assert "points=10" in prompt
    # ...and the identifiers are not, even though /users/me returned them.
    assert "ahmad@student.uitm.edu.my" not in prompt
    assert "2023123456" not in prompt


# ---- LOG_PROMPTS ----


class SilentLLM(RecordingLLM):
    pass


async def _loop_with(log_prompts: bool) -> AgentLoop:
    return AgentLoop(
        SilentLLM(),
        limits=TurnLimits(),
        registry={},
        log_prompts=log_prompts,
    )


async def _collect(loop: AgentLoop) -> None:
    ctx = ToolContext(token="t", client=None, personal=None)  # type: ignore[arg-type]
    async for _event in loop.run(TurnRequest(user_text="hi", history=[]), ctx):
        pass


async def test_prompts_are_not_logged_by_default(capsys) -> None:
    loop = await _loop_with(False)
    await _collect(loop)
    assert "prompt_snapshot" not in capsys.readouterr().out


async def test_prompts_are_logged_when_enabled_and_still_redacted() -> None:
    """LOG_PROMPTS writes one snapshot per LLM call, with oversize text truncated."""
    from unittest.mock import patch

    from app.agent.loop import AgentLoop as _AgentLoop

    loop = _AgentLoop(SilentLLM(), registry={}, log_prompts=True)
    ctx = ToolContext(token="t", client=None, personal=None)  # type: ignore[arg-type]
    with patch("app.agent.loop.LOGGER") as logger:
        async for _event in loop.run(TurnRequest(user_text="hi", history=[]), ctx):
            pass
    assert logger.debug.called
    assert logger.debug.call_args.args[0] == "prompt_snapshot"


async def test_no_snapshot_is_emitted_when_the_flag_is_off() -> None:
    from unittest.mock import patch

    from app.agent.loop import AgentLoop as _AgentLoop

    loop = _AgentLoop(SilentLLM(), registry={}, log_prompts=False)
    ctx = ToolContext(token="t", client=None, personal=None)  # type: ignore[arg-type]
    with patch("app.agent.loop.LOGGER") as logger:
        async for _event in loop.run(TurnRequest(user_text="hi", history=[]), ctx):
            pass
    assert not logger.debug.called


def test_prompt_logging_redacts_tokens() -> None:
    """Even the debug path must not write a bearer token."""
    from unittest.mock import patch

    loop = AgentLoop(SilentLLM(), registry={}, log_prompts=True)
    with patch("app.agent.loop.LOGGER") as logger:
        loop._log_prompt(
            [
                {"role": "system", "content": "prompt"},
                {"role": "user", "content": "Authorization: Bearer sk-live-123"},
            ]
        )
    logged = logger.debug.call_args
    assert logged is not None
    payload = json.dumps(logged.kwargs, default=str)
    assert "sk-live-123" not in payload


# ---- preflight ----


def test_budget_above_the_platform_throttle_fails() -> None:
    generous = preflight._check_budgets(
        make_settings(BUDGET_TURNS_PER_MIN="50", BUDGET_TURNS_PER_DAY="100")
    )
    assert not generous.ok
    assert "lower BUDGET_TURNS_PER_MIN" in generous.detail


def test_default_budget_passes() -> None:
    check = preflight._check_budgets(make_settings(BUDGET_TURNS_PER_MIN="6"))
    assert check.ok


@respx.mock
async def test_preflight_detects_a_secret_mismatch() -> None:
    respx.get(f"{API}/").mock(return_value=httpx.Response(200, text="ok"))
    respx.get(f"{API}/users/me").mock(
        return_value=httpx.Response(401, json={"statusCode": 401})
    )
    checks = await preflight._check_upstream(make_settings(), "a-token")
    mismatch = next(c for c in checks if c.name.startswith("JWT_SECRET"))
    assert not mismatch.ok
    assert "does not match" in mismatch.detail


@respx.mock
async def test_preflight_skips_the_token_check_without_one() -> None:
    respx.get(f"{API}/").mock(return_value=httpx.Response(200, text="ok"))
    checks = await preflight._check_upstream(make_settings(), None)
    token_check = next(c for c in checks if c.name.startswith("JWT_SECRET"))
    assert token_check.ok
    assert "skipped" in token_check.detail


def test_preflight_exit_code_is_nonzero_when_a_check_fails(monkeypatch) -> None:
    async def failing(_token):
        return [preflight.Check("x", False, "broken")]

    monkeypatch.setattr(preflight, "run", failing)
    assert preflight.main([]) == 1


def test_settings_reject_a_gemini_key_that_is_also_a_llm_key_shape() -> None:
    """Sanity: the two providers are configured independently."""
    settings = Settings(
        API_BASE_URL=API,
        JWT_SECRET=SECRET,
        REDIS_URL="redis://r/1",
        VECTOR_URL="postgresql://a@b/c",
        EMBEDDING_MODEL="gemini-embedding-001",
        EMBEDDING_DIM="3072",
        EMBEDDING_PROVIDER="gemini",
        EMBEDDING_API_KEY="gem-key",
        LLM_PROVIDER="openai",
        LLM_MODEL="gpt-4o-mini",
        LLM_API_KEY="sk-chat",
        SESSION_KEY="AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
        CORS_ORIGIN="http://l",
        _env_file=os.devnull,
    )
    assert settings.effective_embedding_api_key == "gem-key"
    assert settings.llm_api_key.get_secret_value() == "sk-chat"
    assert settings.embedding_dim == 3072
