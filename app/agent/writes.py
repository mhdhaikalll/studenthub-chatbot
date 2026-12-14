"""The three write tools (spec 6.3) and the summary a human approves.

`humanSummary` is generated here, from validated arguments, never by the model:
the sentence the user clicks Approve on must describe exactly the call that will
run. A validation failure produces no summary and therefore no confirmation event.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date
from typing import Any, Final

from app.agent.tool_schemas import _object

PRIORITIES: Final = ["LOW", "MEDIUM", "HIGH"]
DATE_KEY: Final = {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$"}

CREATE_TASK: Final = {
    "name": "create_task",
    "description": (
        "Create a planner task for the user. Requires their approval before it "
        "runs. Only creates; never modify or delete."
    ),
    "parameters": _object(
        {
            "title": {"type": "string", "minLength": 1, "maxLength": 200},
            "description": {"type": "string", "maxLength": 2000},
            "dueDate": {**DATE_KEY, "description": "Deadline day in Asia/Kuala_Lumpur"},
            "priority": {"type": "string", "enum": PRIORITIES},
        },
        required=["title"],
    ),
}

BOOKMARK_RESOURCE: Final = {
    "name": "bookmark_resource",
    "description": (
        "Save a resource to the user's bookmarks. Requires approval. Idempotent. "
        "It does not download the file and costs no points."
    ),
    "parameters": _object(
        {
            "resourceId": {"type": "string", "format": "uuid"},
            "title": {
                "type": "string",
                "maxLength": 200,
                "description": "Title to show in the approval prompt",
            },
        },
        required=["resourceId"],
    ),
}

POST_COMMENT: Final = {
    "name": "post_comment",
    "description": (
        "Post a comment on a discussion thread, as the user. Requires approval. "
        "Post the user's own words; do not invent opinions or answers for them."
    ),
    "parameters": _object(
        {
            "discussionId": {"type": "string", "format": "uuid"},
            "content": {"type": "string", "minLength": 2, "maxLength": 5000},
        },
        required=["discussionId", "content"],
    ),
}

WRITE_TOOL_SCHEMAS: Final[list[dict[str, Any]]] = [
    CREATE_TASK,
    BOOKMARK_RESOURCE,
    POST_COMMENT,
]


@dataclass(frozen=True, slots=True)
class ValidatedWrite:
    tool: str
    args: dict[str, Any]
    human_summary: str


class InvalidWrite(ValueError):
    """The model asked for a write that would be rejected upstream anyway."""


def _require_uuid(tool: str, value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise InvalidWrite(f"{tool} needs a {name}")
    try:
        return str(uuid.UUID(value))
    except ValueError as exc:
        raise InvalidWrite(f"{tool} needs a UUID {name}") from exc


def _require_date(value: Any) -> str:
    if not isinstance(value, str):
        raise InvalidWrite("dueDate must be YYYY-MM-DD")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise InvalidWrite("dueDate must be a real date") from exc
    return value


def summarize(tool: str, args: dict[str, Any]) -> ValidatedWrite:
    """Validate a write call and describe it in one sentence for the user."""
    if tool == "create_task":
        title = str(args.get("title") or "").strip()
        if not title:
            raise InvalidWrite("create_task needs a title")
        due = _require_date(args["dueDate"]) if args.get("dueDate") else None
        priority = args.get("priority")
        if priority is not None and priority not in PRIORITIES:
            raise InvalidWrite("priority must be LOW, MEDIUM or HIGH")
        when = f" due {due}" if due else ""
        level = f", {priority.lower()} priority" if priority else ""
        # Only what was actually asked for: the approval must show the exact call.
        stored = {"title": title}
        for key, value in (
            ("description", args.get("description")),
            ("dueDate", due),
            ("priority", priority),
        ):
            if value:
                stored[key] = value
        return ValidatedWrite(
            tool=tool,
            args=stored,
            human_summary=f'Create the task "{title}"{when}{level}?',
        )

    if tool == "bookmark_resource":
        resource_id = _require_uuid(tool, args.get("resourceId"), "resourceId")
        title = str(args.get("title") or "this resource").strip()
        return ValidatedWrite(
            tool=tool,
            args={"resourceId": resource_id},
            human_summary=(
                f'Save "{title}" to your bookmarks? This does not download it.'
            ),
        )

    if tool == "post_comment":
        discussion_id = _require_uuid(tool, args.get("discussionId"), "discussionId")
        content = str(args.get("content") or "").strip()
        if len(content) < 2:
            raise InvalidWrite("post_comment needs content")
        shown = content if len(content) <= 280 else content[:277] + "..."
        return ValidatedWrite(
            tool=tool,
            args={"discussionId": discussion_id, "content": content},
            human_summary=f'Post this comment on the discussion?\n\n"{shown}"',
        )

    raise InvalidWrite(f"{tool} is not a write tool")
