"""JSON schemas for the personal tools (P3, spec 6.3).

None of these take a user id: the caller is the token. `mentor_availability`
takes a mentor id, which addresses a public schedule and never private account
data. `additionalProperties: false` everywhere.
"""

from __future__ import annotations

from typing import Any, Final

from app.agent.tool_schemas import _object

DATE_KEY: Final = {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$"}

MY_PROFILE: Final = {
    "name": "my_profile",
    "description": (
        "The caller's own profile: display name, programme, year, interests and "
        "point balance. Use it for 'how many points do I have' and 'what's my "
        "programme'. Never reveal email or student id."
    ),
    "parameters": _object({}),
}

MY_AGENDA: Final = {
    "name": "my_agenda",
    "description": (
        "The caller's tasks and mentoring sessions in one ordered list, with "
        "daysUntilDue and isOverdue computed in Asia/Kuala_Lumpur. Use those "
        "values; do not compute dates yourself."
    ),
    "parameters": _object(
        {
            "from": {**DATE_KEY, "description": "First day (default: 7 days ago)"},
            "to": {
                **DATE_KEY,
                "description": "Last day (default: 30 days ahead, max 62 days)",
            },
        }
    ),
}

MY_NOTIFICATIONS: Final = {
    "name": "my_notifications",
    "description": (
        "The caller's notifications, newest first, with unread state. Use it for "
        "'any news?', 'what did I miss?', 'do I have unread notifications?'."
    ),
    "parameters": _object(
        {
            "unreadOnly": {"type": "boolean", "default": False},
            "limit": {"type": "integer", "minimum": 1, "maximum": 30, "default": 10},
        }
    ),
}

MY_MENTORING: Final = {
    "name": "my_mentoring",
    "description": (
        "The caller's mentoring spaces with their own role (MENTOR or MENTEE), "
        "status and goals. Use it for 'my mentees', 'who is mentoring me'."
    ),
    "parameters": _object(
        {
            "status": {
                "type": "string",
                "enum": ["ACTIVE", "COMPLETED"],
                "default": "ACTIVE",
            }
        }
    ),
}

RECOMMEND_MENTORS: Final = {
    "name": "recommend_mentors",
    "description": (
        "Mentors ranked for this caller by the platform's own recommender "
        "(course, topic, their interests). Prefer it over find_mentors when the "
        "user asks 'who could help me with X?'. Results ARE personalised."
    ),
    "parameters": _object(
        {
            "courseCode": {"type": "string", "maxLength": 20},
            "topic": {"type": "string", "maxLength": 200},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
        }
    ),
}

MENTOR_AVAILABILITY: Final = {
    "name": "mentor_availability",
    "description": (
        "A mentor's free windows over a date range, computed by the platform in "
        "Asia/Kuala_Lumpur. Use it to suggest times; never invent a slot."
    ),
    "parameters": _object(
        {
            "mentorId": {"type": "string", "format": "uuid"},
            "from": {**DATE_KEY, "description": "First day (default: today)"},
            "to": {**DATE_KEY, "description": "Last day (max 62 days after from)"},
        },
        required=["mentorId"],
    ),
}

PERSONAL_TOOL_SCHEMAS: Final[list[dict[str, Any]]] = [
    MY_PROFILE,
    MY_AGENDA,
    MY_NOTIFICATIONS,
    MY_MENTORING,
    RECOMMEND_MENTORS,
    MENTOR_AVAILABILITY,
]
