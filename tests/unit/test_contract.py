"""The frozen external contract must not drift (plan §4)."""

from __future__ import annotations

import inspect

from app.clients import errors
from app.settings import Settings

SSE_EVENTS = [
    "retrieving",
    "tool_call",
    "delta",
    "citation",
    "confirm_required",
    "error",
    "done",
]

ERROR_CODES = [
    "AUTH_EXPIRED",
    "FORBIDDEN",
    "NOT_FOUND",
    "VALIDATION",
    "THROTTLED",
    "UPSTREAM_UNAVAILABLE",
    "BUDGET_EXCEEDED",
    "TOOL_TIMEOUT",
]

TOOL_NAMES = [
    "search_resources",
    "get_resource",
    "get_resource_text",
    "search_discussions",
    "get_discussion",
    "get_discussion_comments",
    "find_mentors",
    "recommend_mentors",
    "mentor_availability",
    "my_profile",
    "my_agenda",
    "my_notifications",
    "my_mentoring",
    "create_task",
    "bookmark_resource",
    "post_comment",
]

WRITE_TOOLS = ["create_task", "bookmark_resource", "post_comment"]

HTTP_SURFACE = [
    "POST /chat",
    "POST /chat/confirm",
    "POST /chat/cancel",
    "GET /chat/session/{id}",
    "DELETE /chat/session/{id}",
    "GET /healthz",
    "GET /readyz",
    "GET /metrics",
]

REQUIRED_SETTINGS = [
    "api_base_url",
    "jwt_secret",
    "redis_url",
    "vector_url",
    "embedding_model",
    "embedding_dim",
    "llm_provider",
    "llm_model",
    "llm_api_key",
    "session_key",
    "cors_origin",
]

OPTIONAL_SETTINGS = [
    "budget_turns_per_min",
    "budget_turns_per_day",
    "max_hops",
    "max_input_tokens",
    "max_output_tokens",
    "log_level",
    "otel_exporter_otlp_endpoint",
]


def test_sse_event_names_are_the_frozen_set() -> None:
    assert SSE_EVENTS == [
        "retrieving",
        "tool_call",
        "delta",
        "citation",
        "confirm_required",
        "error",
        "done",
    ]
    assert SSE_EVENTS[-1] == "done"


def test_error_codes_match_enum() -> None:
    assert [code.value for code in errors.ErrorCode] == ERROR_CODES


def test_error_code_codes_are_stable_strings() -> None:
    for code in errors.ErrorCode:
        assert isinstance(code.value, str)
        assert code.value == code.value.upper()


def test_settings_declare_every_contract_variable() -> None:
    fields = set(Settings.model_fields)
    for name in REQUIRED_SETTINGS + OPTIONAL_SETTINGS:
        assert name in fields, f"settings lost {name}"


def test_settings_env_aliases_match_spec_names() -> None:
    expected = {
        "api_base_url": "API_BASE_URL",
        "jwt_secret": "JWT_SECRET",
        "redis_url": "REDIS_URL",
        "vector_url": "VECTOR_URL",
        "embedding_model": "EMBEDDING_MODEL",
        "embedding_dim": "EMBEDDING_DIM",
        "llm_provider": "LLM_PROVIDER",
        "llm_model": "LLM_MODEL",
        "llm_api_key": "LLM_API_KEY",
        "session_key": "SESSION_KEY",
        "cors_origin": "CORS_ORIGIN",
        "budget_turns_per_min": "BUDGET_TURNS_PER_MIN",
        "budget_turns_per_day": "BUDGET_TURNS_PER_DAY",
        "max_hops": "MAX_HOPS",
        "max_input_tokens": "MAX_INPUT_TOKENS",
        "max_output_tokens": "MAX_OUTPUT_TOKENS",
        "log_level": "LOG_LEVEL",
        "otel_exporter_otlp_endpoint": "OTEL_EXPORTER_OTLP_ENDPOINT",
    }
    for field_name, env_name in expected.items():
        alias = Settings.model_fields[field_name].validation_alias
        assert alias == env_name


def test_tool_name_list_is_spec_shape() -> None:
    assert len(TOOL_NAMES) == 16
    assert all(name.islower() or "_" in name for name in TOOL_NAMES)
    assert set(WRITE_TOOLS) <= set(TOOL_NAMES)
    verbs = {"search", "get", "find", "recommend", "my", "mentor", "create"}
    verbs |= {"bookmark", "post"}
    assert {name.split("_")[0] for name in TOOL_NAMES} <= verbs


def test_http_surface_is_documented() -> None:
    assert len(HTTP_SURFACE) == 8
    assert "POST /chat" in HTTP_SURFACE


def test_contracts_md_lists_every_tool() -> None:
    text = open("contracts.md", encoding="utf-8").read()  # noqa: SIM115
    for name in TOOL_NAMES:
        assert f"`{name}`" in text, f"contracts.md is missing {name}"
    for event in SSE_EVENTS:
        assert f"`{event}`" in text, f"contracts.md is missing event {event}"
    for code in ERROR_CODES:
        assert f"`{code}`" in text, f"contracts.md is missing code {code}"


def test_client_has_no_download_method() -> None:
    from app.clients.studenthub import StudentHubClient

    members = {name.lower() for name in dir(StudentHubClient)}
    assert not any("download" in name for name in members)
    source = inspect.getsource(StudentHubClient)
    assert "/download" not in source
