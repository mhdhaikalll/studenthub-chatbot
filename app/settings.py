"""Environment settings. The only module that reads process environment values.

Mirrors `backend-v2/src/auth/jwt.config.ts`: both services refuse to boot on a
missing or weak secret, so a misconfiguration fails at startup instead of at the
first chat turn.
"""

from __future__ import annotations

import base64
import binascii
import os
from functools import lru_cache
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

MIN_JWT_SECRET_LENGTH = 16
SESSION_KEY_BYTES = 32
# pgvector's HNSW index supports up to 2000 dims for vector; larger models
# (Gemini's 3072) need halfvec, which `migrations/002` creates automatically.
EXPECTED_EMBEDDING_DIM = 1536
MIN_EMBEDDING_DIM = 64
MAX_EMBEDDING_DIM = 8192

LlmProvider = Literal["openai", "azure", "anthropic", "ollama", "gemini", "custom"]
# `keyword` needs no embedding provider; `hybrid` adds semantic search on top.
RetrievalMode = Literal["keyword", "hybrid"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # CHATBOT_ENV_FILE lets integration runs and tests point at a different
        # dotenv (or at a missing path, meaning "read no file").
        env_file=os.environ.get("CHATBOT_ENV_FILE", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    api_base_url: str = Field(validation_alias="API_BASE_URL")
    jwt_secret: SecretStr = Field(validation_alias="JWT_SECRET")
    redis_url: SecretStr = Field(validation_alias="REDIS_URL")
    vector_url: SecretStr = Field(validation_alias="VECTOR_URL")

    embedding_model: str = Field(validation_alias="EMBEDDING_MODEL")
    embedding_dim: int = Field(
        default=EXPECTED_EMBEDDING_DIM, validation_alias="EMBEDDING_DIM"
    )
    # Embeddings come from their own provider far more often than not (Gemini for
    # embeddings, a chat model elsewhere). Each falls back to the LLM settings, so
    # a single-provider deployment keeps working as before.
    embedding_provider: LlmProvider = Field(
        default="openai", validation_alias="EMBEDDING_PROVIDER"
    )
    embedding_api_key: SecretStr | None = Field(
        default=None, validation_alias="EMBEDDING_API_KEY"
    )
    embedding_base_url: str | None = Field(
        default=None, validation_alias="EMBEDDING_BASE_URL"
    )

    llm_provider: LlmProvider = Field(validation_alias="LLM_PROVIDER")
    llm_model: str = Field(validation_alias="LLM_MODEL")
    llm_api_key: SecretStr = Field(validation_alias="LLM_API_KEY")
    llm_base_url: str | None = Field(default=None, validation_alias="LLM_BASE_URL")

    session_key: SecretStr = Field(validation_alias="SESSION_KEY")
    session_pepper: SecretStr | None = Field(
        default=None, validation_alias="SESSION_PEPPER"
    )
    session_ttl_seconds: int = Field(
        default=1800, validation_alias="SESSION_TTL_SECONDS"
    )

    budget_turns_per_min: int = Field(
        default=6, validation_alias="BUDGET_TURNS_PER_MIN"
    )
    budget_turns_per_day: int = Field(
        default=100, validation_alias="BUDGET_TURNS_PER_DAY"
    )

    max_hops: int = Field(default=5, validation_alias="MAX_HOPS")
    max_input_tokens: int = Field(default=12_000, validation_alias="MAX_INPUT_TOKENS")
    max_output_tokens: int = Field(default=1000, validation_alias="MAX_OUTPUT_TOKENS")
    max_tool_calls: int = Field(default=8, validation_alias="MAX_TOOL_CALLS")
    # A hosted model on a shared endpoint can take 10-20 s per call and a turn may
    # make several. 30 s turned healthy slow turns into timeouts.
    turn_timeout_seconds: float = Field(
        default=60.0, validation_alias="TURN_TIMEOUT_SECONDS"
    )
    # A turn can call the platform API up to 8 times; at 10 s a healthy but busy
    # API looked like an outage. 20 s still leaves room inside the 30 s turn cap.
    upstream_timeout_seconds: float = Field(
        default=20.0, validation_alias="UPSTREAM_TIMEOUT_SECONDS"
    )

    cors_origin: str = Field(validation_alias="CORS_ORIGIN")
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")
    log_prompts: bool = Field(default=False, validation_alias="LOG_PROMPTS")
    otel_exporter_otlp_endpoint: str | None = Field(
        default=None, validation_alias="OTEL_EXPORTER_OTLP_ENDPOINT"
    )

    # P6, off by default: a reranker changes retrieval output, so enabling it is a
    # deliberate, observable decision (RERANK_ENABLED=true).
    rerank_enabled: bool = Field(default=False, validation_alias="RERANK_ENABLED")

    # `keyword` is a supported deployment, not a degraded one: the bot searches by
    # text, filters and tags with no embedding provider at all. `hybrid` adds
    # semantic search on top. Defaulting to keyword means a deployment that has not
    # configured embeddings is honest about it instead of reporting a fault.
    retrieval_mode: RetrievalMode = Field(
        default="keyword", validation_alias="RETRIEVAL_MODE"
    )

    # Content search with no embedder: full-text search over file excerpts in the
    # chatbot's own Postgres (migration 003). Off by default so an existing
    # deployment changes nothing until its operator applies the migration.
    lexical_index_enabled: bool = Field(
        default=False, validation_alias="LEXICAL_INDEX_ENABLED"
    )
    # One LLM call per changed file at ingest time, never per question.
    summary_enabled: bool = Field(default=False, validation_alias="SUMMARY_ENABLED")

    watch_max_connections: int = Field(
        default=0, validation_alias="WATCH_MAX_CONNECTIONS"
    )

    @field_validator("jwt_secret")
    @classmethod
    def _jwt_secret_strength(cls, value: SecretStr) -> SecretStr:
        secret = value.get_secret_value()
        if len(secret) < MIN_JWT_SECRET_LENGTH:
            raise ValueError(
                f"JWT_SECRET must be at least {MIN_JWT_SECRET_LENGTH} characters"
            )
        return value

    @field_validator("api_base_url")
    @classmethod
    def _valid_base_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise ValueError("API_BASE_URL must be an absolute http(s) URL")
        return value.rstrip("/")

    @field_validator("redis_url")
    @classmethod
    def _redis_scheme(cls, value: SecretStr) -> SecretStr:
        scheme = urlsplit(value.get_secret_value()).scheme
        if scheme not in {"redis", "rediss", "unix"}:
            raise ValueError("REDIS_URL must use redis://, rediss:// or unix://")
        return value

    @field_validator("vector_url")
    @classmethod
    def _vector_scheme(cls, value: SecretStr) -> SecretStr:
        scheme = urlsplit(value.get_secret_value()).scheme
        if not scheme.startswith("postgres"):
            raise ValueError("VECTOR_URL must be a postgresql:// URL")
        return value

    @field_validator("embedding_dim")
    @classmethod
    def _embedding_dim_is_a_valid_vector_size(cls, value: int) -> int:
        # The dimension is now a deployment choice (Gemini serves 3072, OpenAI
        # 1536), so it is bounded rather than pinned to one model. The table must
        # match: `migrations/002_...` or `app.retrieval.vectors` verifies it at
        # startup and `--backfill` rebuilds after a change.
        if not MIN_EMBEDDING_DIM <= value <= MAX_EMBEDDING_DIM:
            raise ValueError(
                f"EMBEDDING_DIM must be between {MIN_EMBEDDING_DIM} and "
                f"{MAX_EMBEDDING_DIM}"
            )
        return value

    @field_validator("session_key")
    @classmethod
    def _session_key_shape(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value()
        try:
            decoded = base64.b64decode(raw, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("SESSION_KEY must be valid base64") from exc
        if len(decoded) != SESSION_KEY_BYTES:
            raise ValueError(
                f"SESSION_KEY must decode to exactly {SESSION_KEY_BYTES} bytes"
            )
        return value

    @field_validator("cors_origin")
    @classmethod
    def _cors_has_origins(cls, value: str) -> str:
        origins = cors_origins(value)
        if not origins:
            raise ValueError("CORS_ORIGIN must list at least one origin")
        return value

    @model_validator(mode="after")
    def _budget_below_platform_throttle(self) -> Settings:
        # The platform throttles 100 req/min globally; the bot must never be the
        # reason a student is locked out of the real app.
        if self.budget_turns_per_min > 100 or self.budget_turns_per_day > 100:
            raise ValueError(
                "BUDGET_TURNS_PER_MIN/DAY must not exceed the platform's 100/min"
            )
        if self.max_hops < 1 or self.max_hops > 5:
            raise ValueError("MAX_HOPS must be between 1 and 5")
        if self.summary_enabled and not self.lexical_index_enabled:
            raise ValueError("SUMMARY_ENABLED requires LEXICAL_INDEX_ENABLED=true")
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return cors_origins(self.cors_origin)

    @property
    def effective_embedding_api_key(self) -> str:
        """Embedding key, falling back to the LLM key for single-provider setups."""
        secret = self.embedding_api_key or self.llm_api_key
        return secret.get_secret_value()

    @property
    def effective_embedding_base_url(self) -> str | None:
        return self.embedding_base_url or self.llm_base_url


def cors_origins(raw: str) -> list[str]:
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def import_without_dotenv() -> None:
    """Import litellm without letting it load `.env` into the environment.

    litellm calls `load_dotenv()` at import time, which copies a `.env` file into
    `os.environ` behind this module's back. Configuration belongs to `Settings`
    alone, so the environment is snapshotted and restored around that import.
    """
    import sys

    if "litellm" in sys.modules:
        return
    snapshot = dict(os.environ)
    try:
        import litellm  # noqa: F401 - imported for its side effect on sys.modules
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings. Fails fast: pydantic raises on invalid values."""
    return Settings()
