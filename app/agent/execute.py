"""Runs an approved write exactly once (spec 8.4 step 7).

Reached only from `POST /chat/confirm`, after the pending write was claimed
atomically. It re-validates the stored arguments, because what was proposed is
what must run, and turns the upstream answer into the §6.4 envelope the loop
already knows how to render.
"""

from __future__ import annotations

from typing import Any

from app.agent.base import ToolResult
from app.agent.writes import InvalidWrite, summarize
from app.clients.errors import UpstreamError
from app.clients.writes import WriteClient


async def execute_approved(
    client: WriteClient, token: str, tool: str, args: dict[str, Any]
) -> ToolResult:
    try:
        validated = summarize(tool, args)
    except InvalidWrite as exc:
        from app.clients.errors import ErrorCode, ErrorInfo

        return ToolResult(
            ok=False,
            error=ErrorInfo(
                code=ErrorCode.VALIDATION,
                userMessage=f"That change can't be made: {exc}",
            ),
        )

    try:
        if validated.tool == "create_task":
            # Stored args use the API's wire names; the client takes Python names.
            task = await client.create_task(
                token,
                title=validated.args["title"],
                description=validated.args.get("description"),
                due_date=validated.args.get("dueDate"),
                priority=validated.args.get("priority"),
            )
            return ToolResult(
                ok=True,
                data=[
                    {
                        "id": task.id,
                        "title": task.title,
                        "dueDate": task.dueDate,
                        "priority": task.priority,
                        "status": task.status,
                    }
                ],
                meta={"created": True, "kind": "task"},
            )

        if validated.tool == "bookmark_resource":
            await client.bookmark_resource(token, validated.args["resourceId"])
            return ToolResult(
                ok=True,
                data=[
                    {
                        "resourceId": validated.args["resourceId"],
                        "viewerHasBookmarked": True,
                    }
                ],
                meta={"created": True, "kind": "bookmark"},
            )

        comment = await client.post_comment(
            token,
            validated.args["discussionId"],
            content=validated.args["content"],
        )
        return ToolResult(
            ok=True,
            data=[
                {
                    "id": comment.id,
                    "discussionId": validated.args["discussionId"],
                    "content": comment.content,
                    "createdAt": comment.createdAt,
                }
            ],
            meta={"created": True, "kind": "comment"},
        )
    except UpstreamError as exc:
        # A 402/404/401 after approval is reported, never retried: the user
        # approved one call, not a campaign.
        return ToolResult(ok=False, error=exc.info())
