"""JSON schemas handed to the model (spec §6.3).

Only `read_public` and `read_private` tools exist in P1. Write schemas arrive in
P4; `additionalProperties: false` everywhere so a stray argument is rejected
before it reaches a client method.
"""

from __future__ import annotations

from typing import Any, Final

RESOURCE_FILE_TYPES: Final = ["pdf", "docx", "pptx", "csv"]
RESOURCE_SORTS: Final = ["relevance", "recent", "popular"]
DISCUSSION_SORTS: Final = ["relevance", "recent", "top", "discussed"]


def _object(
    properties: dict[str, Any],
    *,
    required: list[str] | None = None,
) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema


SEARCH_RESOURCES: Final = {
    "name": "search_resources",
    "description": (
        "Search uploaded academic files by free text, course code, category or "
        "tag. Returns metadata plus viewerHasAccess (whether the caller can "
        "download without paying)."
    ),
    "parameters": _object(
        {
            "query": {"type": "string", "maxLength": 200},
            "courseCode": {"type": "string", "maxLength": 20},
            "category": {"type": "string", "maxLength": 60},
            "tag": {
                "type": "string",
                "maxLength": 40,
                "description": "Canonical lowercase slug, e.g. web-dev",
            },
            "fileType": {"type": "string", "enum": RESOURCE_FILE_TYPES},
            "sort": {
                "type": "string",
                "enum": RESOURCE_SORTS,
                "default": "relevance",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "default": 8,
            },
        }
    ),
}

GET_RESOURCE: Final = {
    "name": "get_resource",
    "description": (
        "Fetch one resource's metadata by id, including whether the caller "
        "already has download access."
    ),
    "parameters": _object(
        {"resourceId": {"type": "string", "format": "uuid"}},
        required=["resourceId"],
    ),
}

GET_RESOURCE_TEXT: Final = {
    "name": "get_resource_text",
    "description": (
        "Read the extracted text of one uploaded file to answer a question about "
        "its contents. Returns a bounded excerpt, never the file: when "
        "meta.truncated is true, the excerpt covers only the start of the document."
    ),
    "parameters": _object(
        {"resourceId": {"type": "string", "format": "uuid"}},
        required=["resourceId"],
    ),
}

SEARCH_DISCUSSIONS: Final = {
    "name": "search_discussions",
    "description": (
        "Search Q&A threads by free text, course code or tag. List items carry "
        "a short excerpt; fetch the thread for the full body."
    ),
    "parameters": _object(
        {
            "query": {"type": "string", "maxLength": 200},
            "courseCode": {"type": "string", "maxLength": 20},
            "category": {"type": "string", "maxLength": 60},
            "tag": {
                "type": "string",
                "maxLength": 40,
                "description": "Canonical lowercase slug",
            },
            "sort": {
                "type": "string",
                "enum": DISCUSSION_SORTS,
                "default": "relevance",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "default": 8,
            },
        }
    ),
}

GET_DISCUSSION: Final = {
    "name": "get_discussion",
    "description": "Fetch one discussion thread with its full body.",
    "parameters": _object(
        {"discussionId": {"type": "string", "format": "uuid"}},
        required=["discussionId"],
    ),
}

GET_DISCUSSION_COMMENTS: Final = {
    "name": "get_discussion_comments",
    "description": (
        "Fetch the visible comments of a discussion, oldest first. Hidden "
        "comments are never returned, so a summary cannot claim to cover them."
    ),
    "parameters": _object(
        {"discussionId": {"type": "string", "format": "uuid"}},
        required=["discussionId"],
    ),
}

FIND_MENTORS: Final = {
    "name": "find_mentors",
    "description": (
        "Find peer mentors by expertise tag, course, program or name. Returns "
        "public mentor profiles only."
    ),
    "parameters": _object(
        {
            "expertise": {
                "type": "string",
                "maxLength": 40,
                "description": "Canonical lowercase slug, e.g. database",
            },
            "course": {"type": "string", "maxLength": 20},
            "program": {"type": "string", "maxLength": 120},
            "search": {"type": "string", "maxLength": 200},
            "level": {
                "type": "string",
                "enum": ["BEGINNER", "INTERMEDIATE", "ADVANCED"],
            },
            "hasCapacity": {"type": "boolean"},
            "sort": {
                "type": "string",
                "enum": ["relevance", "recent", "rating", "experienced"],
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "default": 8,
            },
        }
    ),
}

READ_TOOL_SCHEMAS: Final[list[dict[str, Any]]] = [
    SEARCH_RESOURCES,
    GET_RESOURCE,
    GET_RESOURCE_TEXT,
    SEARCH_DISCUSSIONS,
    GET_DISCUSSION,
    GET_DISCUSSION_COMMENTS,
    FIND_MENTORS,
]
