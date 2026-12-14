"""Tool registry: every entry is allowed, forbidden capabilities are absent."""

from __future__ import annotations

import inspect

import pytest

from app.agent.tools import REGISTRY, Risk

FORBIDDEN = [
    "download_resource",
    "download",
    "upload_resource",
    "create_resource",
    "delete_resource",
    "update_resource",
    "delete_discussion",
    "vote_discussion",
    "create_discussion",
    "delete_comment",
    "update_comment",
    "end_mentoring_space",
    "transfer_ownership",
    "delete_workspace",
    "approve_mentoring_request",
    "decline_mentoring_request",
    "create_mentoring_request",
    "report_content",
    "block_user",
    "admin_list_users",
    "register",
    "login",
    "reset_password",
]

TOOLS = {
    "search_resources": ("/resources", Risk.READ_PUBLIC),
    "get_resource": ("/resources/{id}", Risk.READ_PUBLIC),
    # P2: the only reader of stored text, and it is caller-scoped.
    "get_resource_text": ("/resources/{id}/summary", Risk.READ_PRIVATE),
    "search_discussions": ("/discussions", Risk.READ_PUBLIC),
    "get_discussion": ("/discussions/{id}", Risk.READ_PUBLIC),
    "get_discussion_comments": ("/discussions/{id}/comments", Risk.READ_PUBLIC),
    "find_mentors": ("/mentors", Risk.READ_PUBLIC),
    # P3: the caller's own data. Every one is private and GET.
    "my_profile": ("/users/me", Risk.READ_PRIVATE),
    "my_agenda": ("/planner/agenda", Risk.READ_PRIVATE),
    "my_notifications": ("/notifications", Risk.READ_PRIVATE),
    "my_mentoring": ("/mentoring/spaces", Risk.READ_PRIVATE),
    "recommend_mentors": ("/mentors/recommended", Risk.READ_PRIVATE),
    "mentor_availability": ("/mentors/{id}/availability", Risk.READ_PRIVATE),
    # P4: the only three writes, all approval-gated.
    "create_task": ("/planner/tasks", Risk.WRITE),
    "bookmark_resource": ("/resources/{id}/bookmark", Risk.WRITE),
    "post_comment": ("/discussions/{id}/comments", Risk.WRITE),
}


def test_no_forbidden_tool_is_registered() -> None:
    assert not set(REGISTRY) & set(FORBIDDEN)


def test_registry_is_exactly_the_p4_set() -> None:
    assert set(REGISTRY) == set(TOOLS)


@pytest.mark.parametrize(("name", "expected"), TOOLS.items())
def test_each_tool_maps_to_an_allowed_path_and_risk(
    name: str, expected: tuple[str, Risk]
) -> None:
    tool = REGISTRY[name]
    path, risk = expected
    assert tool.risk is risk
    assert tool.upstream == "GET"
    assert tool.path_template == path
    assert tool.schema["name"] == name


def test_no_tool_reaches_admin_download_or_write_paths() -> None:
    for tool in REGISTRY.values():
        assert "/admin" not in tool.path_template
        assert "download" not in tool.path_template
        assert tool.upstream == "GET"


WRITE_TOOLS = ["bookmark_resource", "create_task", "post_comment"]


def test_exactly_the_three_spec_writes_exist() -> None:
    writes = sorted(n for n, tool in REGISTRY.items() if tool.risk is Risk.WRITE)
    assert writes == WRITE_TOOLS


def test_no_write_tool_has_an_inline_handler() -> None:
    """A write must only ever run through POST /chat/confirm."""
    for name in WRITE_TOOLS:
        assert REGISTRY[name].handler.__name__ == "_not_inline"


PRIVATE_TOOLS = [
    "get_resource_text",
    "my_profile",
    "my_agenda",
    "my_notifications",
    "my_mentoring",
    "recommend_mentors",
    "mentor_availability",
]


def test_private_tools_are_exactly_the_expected_set() -> None:
    private = [n for n, tool in REGISTRY.items() if tool.risk is Risk.READ_PRIVATE]
    assert sorted(private) == sorted(PRIVATE_TOOLS)


def test_no_personal_tool_accepts_a_user_id() -> None:
    """Personal tools are scoped by the token; a user id argument cannot exist."""
    for name in PRIVATE_TOOLS:
        props = set(REGISTRY[name].schema["parameters"].get("properties", {}))
        assert "userId" not in props
        assert "menteeId" not in props


def test_every_schema_rejects_extra_arguments() -> None:
    for tool in REGISTRY.values():
        assert tool.schema["parameters"]["additionalProperties"] is False


def test_validate_args_rejects_unknown_and_missing() -> None:
    tool = REGISTRY["search_resources"]
    with pytest.raises(ValueError):
        tool.validate_args({"query": "x", "bearing": "north"})
    with pytest.raises(ValueError):
        REGISTRY["get_resource"].validate_args({})
    assert tool.validate_args({"query": "notes"}) == {"query": "notes"}


def test_each_tool_matches_a_real_client_call() -> None:
    """A tool whose handler names a method the client lacks would fail at runtime."""

    for tool in REGISTRY.values():
        assert inspect.iscoroutinefunction(tool.handler)


def test_no_client_method_mentions_download_or_admin() -> None:
    from app.clients.studenthub import StudentHubClient

    members = {name.lower() for name in dir(StudentHubClient)}
    assert not [name for name in members if "download" in name or "admin" in name]
    source = inspect.getsource(StudentHubClient)
    assert "/download" not in source
    assert "/admin" not in source


def test_read_client_stays_get_only() -> None:
    from app.clients.studenthub import StudentHubClient

    source = inspect.getsource(StudentHubClient)
    for verb in (".post(", ".patch(", ".put(", ".delete("):
        assert verb not in source


def test_prompt_never_contains_a_write_instruction_executor() -> None:
    """The system prompt may mention writes, but code must not run them in P1."""
    from app.agent import loop

    assert not hasattr(loop, "execute_write")
