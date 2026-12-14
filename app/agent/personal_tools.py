"""Handlers for the six personal tools (P3).

Each one collapses the upstream shape into the few fields a prompt can use, and
records what the answer must not overstate in `meta`:
- agenda: `truncated` and the covered range,
- notifications: unread count and page size,
- mentoring: the caller's own role, so "my mentees" vs "my mentor" is unambiguous,
- recommendations: `personalized: true`, which is what allows that word,
- availability: timezone and range, since the platform computes the windows.

Email and student id are dropped here, not just hidden in the prompt.
"""

from __future__ import annotations

import uuid
from typing import Any

from app.agent.messages import Citation
from app.agent.tools import ToolContext, ToolResult
from app.clients.personal_models import (
    AgendaDto,
    MentorAvailabilityDto,
    MentoringSpaceDto,
    NotificationListDto,
)

MAX_NOTIFICATIONS = 30
MAX_SPACES = 20
MAX_WINDOWS = 40


def _clip(text: str | None, limit: int) -> str | None:
    if text is None:
        return None
    return text if len(text) <= limit else text[:limit] + "..."


async def my_profile(ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
    me = await ctx.require_personal("my_profile").get_me(ctx.token)
    # Whitelist: no email, no studentId, no role escalation hints.
    payload = {
        "fullName": me.fullName,
        "program": me.program,
        "yearOfStudy": me.yearOfStudy,
        "points": me.points,
        "interests": me.interest,
        "bio": _clip(me.bio, 300),
        "isEmailVerified": me.isEmailVerified,
    }
    return ToolResult(ok=True, data=[payload], meta={"count": 1, "personalized": True})


async def my_agenda(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    agenda: AgendaDto = await ctx.require_personal("my_agenda").my_agenda(
        ctx.token, from_key=args.get("from"), to=args.get("to")
    )
    items = [
        {
            "id": item.id,
            "kind": item.sourceType,
            "title": item.title,
            "dueDate": item.dueDate,
            "status": item.status,
            "priority": item.priority,
            # Server-computed in Asia/Kuala_Lumpur; the prompt reuses these.
            "daysUntilDue": item.daysUntilDue,
            "isOverdue": item.isOverdue,
            "editable": item.editable,
        }
        for item in agenda.data
    ]
    overdue = [
        item for item in items if item["isOverdue"] and item["status"] != "COMPLETED"
    ]
    return ToolResult(
        ok=True,
        data=items,
        meta={
            "count": len(items),
            "overdue": len(overdue),
            "from": agenda.meta.from_key,
            "to": agenda.meta.to,
            "truncated": agenda.meta.truncated,
            "personalized": True,
        },
    )


async def my_notifications(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    unread_only = bool(args.get("unreadOnly", False))
    limit = max(1, min(int(args.get("limit", 10)), MAX_NOTIFICATIONS))
    page: NotificationListDto = await ctx.require_personal(
        "my_notifications"
    ).my_notifications(ctx.token, limit=limit, unread_only=unread_only)
    items = [
        {
            "type": item.type,
            "title": item.title,
            "message": _clip(item.message, 240),
            "isRead": item.isRead,
            "createdAt": item.createdAt,
        }
        for item in page.data
    ]
    unread = sum(1 for item in items if not item["isRead"])
    return ToolResult(
        ok=True,
        data=items,
        meta={
            "count": len(items),
            "unreadInPage": unread,
            "total": page.meta.total,
            # The page is capped, so "all caught up" must stay conditional.
            "pageIsPartial": page.meta.total > len(items),
            "personalized": True,
        },
    )


async def my_mentoring(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    status = args.get("status", "ACTIVE")
    spaces: list[MentoringSpaceDto] = await ctx.require_personal(
        "my_mentoring"
    ).my_mentoring(ctx.token, status=status)
    data = [
        {
            "id": space.id,
            "title": space.title,
            "status": space.status,
            # Whose mentoring this is, from the caller's own point of view.
            "myRole": space.role,
            "partnerName": (
                space.mentee.fullName
                if space.role == "MENTOR"
                else space.mentor.fullName
            ),
            "goalSummary": _clip(space.goalSummary, 300),
            "startedAt": space.startedAt,
            "url": f"/mentoring/{space.id}",
        }
        for space in spaces[:MAX_SPACES]
    ]
    # No citations: a space is not a resource, thread or mentor card, and the
    # citation contract has no kind for it. The url is in the payload instead.
    return ToolResult(
        ok=True,
        data=data,
        meta={"count": len(data), "personalized": True, "cappedAt": MAX_SPACES},
    )


async def recommend_mentors(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    limit = max(1, min(int(args.get("limit", 5)), 10))
    cards = await ctx.require_personal("recommend_mentors").recommend_mentors(
        ctx.token,
        limit=limit,
        course_code=args.get("courseCode"),
        topic=args.get("topic"),
    )
    data = [
        {
            "userId": card.userId,
            "fullName": card.mentor.fullName,
            "expertise": card.expertise,
            "courseCodes": card.courseCodes,
            "level": card.level,
            "ratingAvg": card.ratingAvg,
            "availability": card.availability,
            "url": f"/mentors/{card.userId}",
        }
        for card in cards
    ]
    return ToolResult(
        ok=True,
        data=data,
        meta={"count": len(data), "personalized": True},
        citations=[
            Citation(
                kind="mentor",
                id=card.userId,
                title=card.mentor.fullName,
                url=f"/mentors/{card.userId}",
            )
            for card in cards
        ],
    )


async def mentor_availability(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    raw_id = args.get("mentorId")
    if not isinstance(raw_id, str):
        raise ValueError("mentor_availability expects a mentor id")
    mentor_id = str(uuid.UUID(raw_id))
    availability: MentorAvailabilityDto = await ctx.require_personal(
        "mentor_availability"
    ).mentor_availability(
        ctx.token, mentor_id, from_key=args.get("from"), to=args.get("to")
    )
    windows = availability.windows[:MAX_WINDOWS]
    return ToolResult(
        ok=True,
        data=[
            {
                "date": window.date,
                "startTime": window.startTime,
                "endTime": window.endTime,
            }
            for window in windows
        ],
        meta={
            "count": len(windows),
            "timezone": availability.timezone,
            "from": availability.from_key,
            "to": availability.to,
            "cappedAt": MAX_WINDOWS,
        },
    )
