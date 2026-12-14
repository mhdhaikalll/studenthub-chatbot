"""Settings fail fast on unsafe or missing configuration."""

from __future__ import annotations

import base64
import os
from collections.abc import Iterator

import pytest
from pydantic import ValidationError

from app.settings import Settings, get_settings

SESSION_KEY = base64.b64encode(os.urandom(32)).decode()


def valid_env() -> dict[str, str]:
    return {
        "API_BASE_URL": "http://app:3000",
        "JWT_SECRET": "a-sufficiently-long-secret",
        "REDIS_URL": "redis://redis:6379/1",
        "VECTOR_URL": "postgresql://chatbot:chatbot@vectors:5432/chatbot_vectors",
        "EMBEDDING_MODEL": "text-embedding-3-small",
        "EMBEDDING_DIM": "1536",
        "LLM_PROVIDER": "openai",
        "LLM_MODEL": "gpt-4o-mini",
        "LLM_API_KEY": "sk-test",
        "SESSION_KEY": SESSION_KEY,
        "CORS_ORIGIN": "http://localhost:5173",
    }


@pytest.fixture(autouse=True)
def _clear_cache() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def build(**overrides: str | None) -> Settings:
    # Never read a developer's real .env: the test supplies every value it needs.
    env = valid_env()
    for key, value in overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    # Never read a developer's .env: the test supplies every value it needs.
    return Settings(_env_file=None, **env)


def test_valid_env_builds() -> None:
    settings = build()
    assert settings.api_base_url == "http://app:3000"
    assert settings.embedding_dim == 1536
    assert settings.budget_turns_per_min == 6
    assert settings.budget_turns_per_day == 100
    assert settings.max_hops == 5
    assert settings.max_output_tokens == 1000
    assert settings.cors_origin_list == ["http://localhost:5173"]


@pytest.mark.parametrize(
    "missing",
    ["API_BASE_URL", "JWT_SECRET", "REDIS_URL", "VECTOR_URL", "SESSION_KEY"],
)
def test_missing_required_value_refuses_to_start(missing: str) -> None:
    with pytest.raises(ValidationError):
        build(**{missing: None})


def test_short_jwt_secret_refuses_to_start() -> None:
    with pytest.raises(ValidationError) as exc:
        build(JWT_SECRET="tooshort")
    assert "JWT_SECRET" in str(exc.value)


def test_relative_api_base_url_rejected() -> None:
    with pytest.raises(ValidationError):
        build(API_BASE_URL="/api")


def test_wrong_redis_scheme_rejected() -> None:
    with pytest.raises(ValidationError):
        build(REDIS_URL="http://localhost:6379")


def test_vector_url_must_be_postgres() -> None:
    with pytest.raises(ValidationError):
        build(VECTOR_URL="http://vectors:6333")


def test_embedding_dim_accepts_any_supported_model_width() -> None:
    """The width is a deployment choice now: Gemini serves 3072, OpenAI 1536."""
    assert build(EMBEDDING_DIM="3072").embedding_dim == 3072
    assert build(EMBEDDING_DIM="1024").embedding_dim == 1024
    assert build(EMBEDDING_DIM="1536").embedding_dim == 1536


@pytest.mark.parametrize("bad", ["8", "0", "16384"])
def test_embedding_dim_is_bounded(bad: str) -> None:
    with pytest.raises(ValidationError):
        build(EMBEDDING_DIM=bad)


def test_gemini_is_a_valid_embedding_provider() -> None:
    settings = build(
        EMBEDDING_PROVIDER="gemini", EMBEDDING_MODEL="gemini-embedding-001"
    )
    assert settings.embedding_provider == "gemini"


def test_embedding_credentials_fall_back_to_the_llm_ones() -> None:
    shared = build()
    assert shared.effective_embedding_api_key == "sk-test"
    assert shared.effective_embedding_base_url is None

    separate = build(
        EMBEDDING_API_KEY="gem-key",
        EMBEDDING_BASE_URL="https://generativelanguage.googleapis.com",
    )
    assert separate.effective_embedding_api_key == "gem-key"
    assert separate.effective_embedding_base_url == (
        "https://generativelanguage.googleapis.com"
    )


def test_session_key_must_be_32_bytes() -> None:
    with pytest.raises(ValidationError):
        build(SESSION_KEY=base64.b64encode(b"short").decode())
    with pytest.raises(ValidationError):
        build(SESSION_KEY="not base64 at all")


def test_budget_cannot_exceed_platform_throttle() -> None:
    with pytest.raises(ValidationError):
        build(BUDGET_TURNS_PER_DAY="500")


def test_max_hops_is_bounded() -> None:
    with pytest.raises(ValidationError):
        build(MAX_HOPS="9")


def test_empty_cors_origin_rejected() -> None:
    with pytest.raises(ValidationError):
        build(CORS_ORIGIN=" , ")


def test_get_settings_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in valid_env().items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.llm_model == "gpt-4o-mini"
