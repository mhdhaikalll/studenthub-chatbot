"""The only place an upstream capability becomes callable by the model.

Design rules:
- A tool not in `REGISTRY` cannot be called, whatever the model says (§6.1).
- `risk` is declared here, never inferred, and asserted in tests.
- Handlers return the §6.4 envelope with §6.5 trimming, so the model never sees a
  raw upstream object and never sees fields it should not have.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

from app.agent.base import (
    Risk,
    Tool,
    ToolContext,
    ToolResult,
)
from app.agent.messages import Citation
from app.agent.personal_schemas import (
    MENTOR_AVAILABILITY,
    MY_AGENDA,
    MY_MENTORING,
    MY_NOTIFICATIONS,
    MY_PROFILE,
    RECOMMEND_MENTORS,
)
from app.agent.personal_tools import (
    mentor_availability,
    my_agenda,
    my_mentoring,
    my_notifications,
    my_profile,
    recommend_mentors,
)
from app.agent.tool_schemas import (
    FIND_MENTORS,
    GET_DISCUSSION,
    GET_DISCUSSION_COMMENTS,
    GET_RESOURCE,
    GET_RESOURCE_TEXT,
    SEARCH_DISCUSSIONS,
    SEARCH_RESOURCES,
)
from app.agent.writes import (
    BOOKMARK_RESOURCE,
    CREATE_TASK,
    POST_COMMENT,
)
from app.clients.errors import ErrorCode, ErrorInfo, UpstreamError
from app.clients.models import (
    DiscussionCommentDto,
    DiscussionDto,
    MentorCardDto,
    ResourceDto,
)
from app.clients.studenthub import DiscussionSort, ResourceSort

MAX_DESCRIPTION_CHARS = 160
MAX_COMMENTS = 30
MAX_COMMENT_CHARS = 400
MAX_RESOURCE_TEXT_CHARS = 4000


# ---- Trimming helpers (§6.5). Whitelists, never blacklists. ----


def _clip(text: str | None, limit: int) -> str | None:
    if text is None:
        return None
    return text if len(text) <= limit else text[:limit] + "..."


def _resource_payload(resource: ResourceDto) -> dict[str, Any]:
    return {
        "id": resource.id,
        "title": resource.title,
        "description": _clip(resource.description, MAX_DESCRIPTION_CHARS),
        "courseCode": resource.courseCode,
        "category": resource.category,
        "tags": resource.tags,
        "fileType": resource.fileType,
        "downloadCost": resource.downloadCost,
        "viewerHasAccess": resource.viewerHasAccess,
        "viewerHasBookmarked": resource.viewerHasBookmarked,
        "downloads": resource.counts.downloads,
        "url": f"/resources/{resource.id}",
    }


def _discussion_payload(discussion: DiscussionDto) -> dict[str, Any]:
    return {
        "id": discussion.id,
        "title": discussion.title,
        "content": discussion.content,
        "category": discussion.category,
        "courseCode": discussion.courseCode,
        "tags": discussion.tags,
        "score": discussion.score,
        "commentCount": discussion.commentCount,
        "createdAt": discussion.createdAt,
        "url": f"/discussions/{discussion.id}",
    }


def _comment_payload(comment: DiscussionCommentDto) -> dict[str, Any]:
    truncated = len(comment.content) > MAX_COMMENT_CHARS
    content = comment.content[:MAX_COMMENT_CHARS]
    return {
        "id": comment.id,
        "content": content + (" [truncated]" if truncated else ""),
        "author": comment.author.fullName,
        "createdAt": comment.createdAt,
    }


def _mentor_payload(card: MentorCardDto) -> dict[str, Any]:
    # No email, studentId, points, or role: public mentor card fields only.
    return {
        "userId": card.userId,
        "fullName": card.mentor.fullName,
        "expertise": card.expertise,
        "courseCodes": card.courseCodes,
        "level": card.level,
        "ratingAvg": card.ratingAvg,
        "ratingCount": card.ratingCount,
        "availability": card.availability,
        "isActive": card.isActive,
        "description": _clip(card.description, MAX_DESCRIPTION_CHARS),
        "url": f"/mentors/{card.userId}",
    }


_UUID_RE = re.compile(r"^[0-9a-fA-F-]{36}$")


def _require_uuid(tool: str, value: Any) -> str:
    if not isinstance(value, str) or not _UUID_RE.match(value):
        raise ValueError(f"{tool} expects a UUID id")
    uuid.UUID(value)  # raises ValueError on a malformed variant
    return value


# ---- Handlers ----


async def _search_resources(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    limit = int(args.get("limit", 8))
    sort_raw = args.get("sort", "relevance")
    page = await ctx.client.list_resources(
        ctx.token,
        q=args.get("query"),
        course_code=args.get("courseCode"),
        category=args.get("category"),
        tag=args.get("tag"),
        file_type=args.get("fileType"),
        sort=ResourceSort(sort_raw),
        limit=max(1, min(limit, 20)),
    )
    citations = [
        Citation(
            kind="resource",
            id=item.id,
            title=item.title,
            url=f"/resources/{item.id}",
            courseCode=item.courseCode,
        )
        for item in page.data
    ]
    return ToolResult(
        ok=True,
        data=[_resource_payload(item) for item in page.data],
        meta={
            "count": len(page.data),
            "personalized": page.meta.personalized,
            "truncated": page.meta.truncated,
            "totalPages": page.meta.totalPages,
        },
        citations=citations,
    )


async def _get_resource(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    resource_id = _require_uuid("get_resource", args.get("resourceId"))
    resource = await ctx.client.get_resource(ctx.token, resource_id)
    citation = Citation(
        kind="resource",
        id=resource.id,
        title=resource.title,
        url=f"/resources/{resource.id}",
        courseCode=resource.courseCode,
    )
    return ToolResult(
        ok=True,
        data=[_resource_payload(resource)],
        meta={"count": 1},
        citations=[citation],
    )


async def _get_resource_text(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    """Read stored text. Excerpt only, and `truncated` is surfaced, not hidden.

    This is the route that reads `extractedText`; it never returns file bytes, so
    it cannot stand in for the download the student pays for (invariant 4).
    """
    resource_id = _require_uuid("get_resource_text", args.get("resourceId"))
    summary = await ctx.client.get_resource_summary(ctx.token, resource_id)
    excerpt = summary.excerpt[:MAX_RESOURCE_TEXT_CHARS]
    return ToolResult(
        ok=True,
        data=[
            {
                "id": summary.id,
                "title": summary.title,
                "excerpt": excerpt,
                "truncated": summary.truncated,
                "url": f"/resources/{summary.id}",
            }
        ],
        meta={
            "count": 1,
            "truncated": summary.truncated,
            "note": (
                "Excerpt only; the full file is behind the download the user "
                "pays for themselves."
            ),
        },
        citations=[
            Citation(
                kind="resource",
                id=summary.id,
                title=summary.title,
                url=f"/resources/{summary.id}",
            )
        ],
    )


async def _search_discussions(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    limit = int(args.get("limit", 8))
    page = await ctx.client.list_discussions(
        ctx.token,
        q=args.get("query"),
        course_code=args.get("courseCode"),
        category=args.get("category"),
        tag=args.get("tag"),
        sort=DiscussionSort(args.get("sort", "relevance")),
        limit=max(1, min(limit, 20)),
    )
    citations = [
        Citation(
            kind="discussion",
            id=item.id,
            title=item.title,
            url=f"/discussions/{item.id}",
            courseCode=item.courseCode,
        )
        for item in page.data
    ]
    return ToolResult(
        ok=True,
        data=[_discussion_payload(item) for item in page.data],
        meta={
            "count": len(page.data),
            "personalized": page.meta.personalized,
            "truncated": page.meta.truncated,
            "totalPages": page.meta.totalPages,
        },
        citations=citations,
    )


async def _get_discussion(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    discussion_id = _require_uuid("get_discussion", args.get("discussionId"))
    discussion = await ctx.client.get_discussion(ctx.token, discussion_id)
    return ToolResult(
        ok=True,
        data=[_discussion_payload(discussion)],
        meta={"count": 1},
        citations=[
            Citation(
                kind="discussion",
                id=discussion.id,
                title=discussion.title,
                url=f"/discussions/{discussion.id}",
                courseCode=discussion.courseCode,
            )
        ],
    )


async def _get_discussion_comments(
    ctx: ToolContext, args: dict[str, Any]
) -> ToolResult:
    discussion_id = _require_uuid("get_discussion_comments", args.get("discussionId"))
    comments = await ctx.client.get_discussion_comments(ctx.token, discussion_id)
    visible = comments[:MAX_COMMENTS]
    return ToolResult(
        ok=True,
        data=[_comment_payload(comment) for comment in visible],
        meta={
            "count": len(visible),
            "totalVisible": len(comments),
            # Comments return oldest first; hidden ones are never visible.
            "cappedAt": MAX_COMMENTS,
        },
        citations=[],
    )


async def _find_mentors(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    page = await ctx.client.find_mentors(
        ctx.token,
        expertise=args.get("expertise"),
        course=args.get("course"),
        program=args.get("program"),
        search=args.get("search"),
        level=args.get("level"),
        has_capacity=args.get("hasCapacity"),
        sort=args.get("sort"),
        limit=max(1, min(int(args.get("limit", 8)), 20)),
    )
    citations = [
        Citation(
            kind="mentor",
            id=card.userId,
            title=card.mentor.fullName,
            url=f"/mentors/{card.userId}",
        )
        for card in page.data
    ]
    return ToolResult(
        ok=True,
        data=[_mentor_payload(card) for card in page.data],
        meta={"count": len(page.data), "personalized": page.meta.personalized},
        citations=citations,
    )


async def _not_inline(_ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
    """A write has no inline handler by design.

    The loop stops at confirm_required and the only executor is
    gent/execute.py`, reached from POST /chat/confirm. If this is ever called,
    a code path bypassed the approval gate, so it fails loudly instead of writing.
    """
    raise RuntimeError("write tools execute only through POST /chat/confirm")


REGISTRY: dict[str, Tool] = {
    tool.name: tool
    for tool in (
        Tool(
            name="search_resources",
            risk=Risk.READ_PUBLIC,
            schema=SEARCH_RESOURCES,
            handler=_search_resources,
            upstream="GET",
            path_template="/resources",
        ),
        Tool(
            name="get_resource",
            risk=Risk.READ_PUBLIC,
            schema=GET_RESOURCE,
            handler=_get_resource,
            upstream="GET",
            path_template="/resources/{id}",
        ),
        Tool(
            name="get_resource_text",
            # Authenticated upstream and it reads stored text, so it is private:
            # the caller's own entitlement decides what the excerpt may show.
            risk=Risk.READ_PRIVATE,
            schema=GET_RESOURCE_TEXT,
            handler=_get_resource_text,
            upstream="GET",
            path_template="/resources/{id}/summary",
        ),
        Tool(
            name="search_discussions",
            risk=Risk.READ_PUBLIC,
            schema=SEARCH_DISCUSSIONS,
            handler=_search_discussions,
            upstream="GET",
            path_template="/discussions",
        ),
        Tool(
            name="get_discussion",
            risk=Risk.READ_PUBLIC,
            schema=GET_DISCUSSION,
            handler=_get_discussion,
            upstream="GET",
            path_template="/discussions/{id}",
        ),
        Tool(
            name="get_discussion_comments",
            risk=Risk.READ_PUBLIC,
            schema=GET_DISCUSSION_COMMENTS,
            handler=_get_discussion_comments,
            upstream="GET",
            path_template="/discussions/{id}/comments",
        ),
        Tool(
            name="find_mentors",
            risk=Risk.READ_PUBLIC,
            schema=FIND_MENTORS,
            handler=_find_mentors,
            upstream="GET",
            path_template="/mentors",
        ),
        # --- P3: the caller's own data. All private, all GET. ---
        Tool(
            name="my_profile",
            risk=Risk.READ_PRIVATE,
            schema=MY_PROFILE,
            handler=my_profile,
            upstream="GET",
            path_template="/users/me",
        ),
        Tool(
            name="my_agenda",
            risk=Risk.READ_PRIVATE,
            schema=MY_AGENDA,
            handler=my_agenda,
            upstream="GET",
            path_template="/planner/agenda",
        ),
        Tool(
            name="my_notifications",
            risk=Risk.READ_PRIVATE,
            schema=MY_NOTIFICATIONS,
            handler=my_notifications,
            upstream="GET",
            path_template="/notifications",
        ),
        Tool(
            name="my_mentoring",
            risk=Risk.READ_PRIVATE,
            schema=MY_MENTORING,
            handler=my_mentoring,
            upstream="GET",
            path_template="/mentoring/spaces",
        ),
        Tool(
            name="recommend_mentors",
            risk=Risk.READ_PRIVATE,
            schema=RECOMMEND_MENTORS,
            handler=recommend_mentors,
            upstream="GET",
            path_template="/mentors/recommended",
        ),
        Tool(
            name="mentor_availability",
            # A mentor's public schedule; auth-gated upstream, so private here.
            risk=Risk.READ_PRIVATE,
            schema=MENTOR_AVAILABILITY,
            handler=mentor_availability,
            upstream="GET",
            path_template="/mentors/{id}/availability",
        ),
        # --- P4: the only writes. Never executed inline; see agent/execute.py. ---
        Tool(
            name="create_task",
            risk=Risk.WRITE,
            schema=CREATE_TASK,
            handler=_not_inline,
            upstream="GET",
            path_template="/planner/tasks",
        ),
        Tool(
            name="bookmark_resource",
            risk=Risk.WRITE,
            schema=BOOKMARK_RESOURCE,
            handler=_not_inline,
            upstream="GET",
            path_template="/resources/{id}/bookmark",
        ),
        Tool(
            name="post_comment",
            risk=Risk.WRITE,
            schema=POST_COMMENT,
            handler=_not_inline,
            upstream="GET",
            path_template="/discussions/{id}/comments",
        ),
    )
}


def get_tool(name: str) -> Tool | None:
    return REGISTRY.get(name)


def is_registered(name: str) -> bool:
    return name in REGISTRY


def error_result(exc: UpstreamError) -> ToolResult:
    return ToolResult(ok=False, error=exc.info())


def is_write(name: str) -> bool:
    tool = REGISTRY.get(name)
    return tool is not None and tool.risk is Risk.WRITE


def auth_expired_result() -> ToolResult:
    return ToolResult(
        ok=False,
        error=ErrorInfo(code=ErrorCode.AUTH_EXPIRED, userMessage="Session expired."),
    )


__all__ = [
    "REGISTRY",
    "Risk",
    "Tool",
    "ToolContext",
    "ToolResult",
    "error_result",
    "get_tool",
    "is_registered",
]
