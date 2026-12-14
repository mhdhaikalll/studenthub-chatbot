"""The only three writes the bot may make (spec 2.4, 8.4).

They live apart from `StudentHubClient` on purpose: everything else in the
codebase is GET-only, and `tests/unit/test_tools.py` asserts the read client still
has no write verb. Nothing here is called unless a human approved the exact call
in `POST /chat/confirm`.

Only creates and a bookmark: there is no update and no delete, so the bot cannot
alter or remove a student's content.
"""

from __future__ import annotations

from typing import Any

import httpx

from app.clients.errors import (
    ToolTimedOut,
    UpstreamUnavailable,
    error_from_status,
)
from app.clients.models import DiscussionCommentDto
from app.clients.personal_models import PlannerItemDto


class WriteClient:
    def __init__(self, http: httpx.AsyncClient, base_url: str, timeout: float) -> None:
        self._http = http
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    async def _post(
        self, token: str, path: str, *, json: dict[str, Any] | None = None
    ) -> httpx.Response:
        try:
            response = await self._http.post(
                f"{self._base_url}{path}",
                json=json,
                headers={"Authorization": f"Bearer {token}"},
                timeout=self._timeout,
            )
        except httpx.TimeoutException as exc:
            raise ToolTimedOut(None, detail=f"timeout on {path}") from exc
        except httpx.HTTPError as exc:
            raise UpstreamUnavailable(
                None, detail=f"transport error on {path}"
            ) from exc
        if response.status_code >= 400:
            try:
                payload: Any = response.json()
            except ValueError:
                payload = None
            raise error_from_status(response.status_code, payload)
        return response

    # POST /planner/tasks -> 201 PlannerTaskDto (same shape as an agenda row)
    async def create_task(
        self,
        token: str,
        *,
        title: str,
        description: str | None = None,
        due_date: str | None = None,
        priority: str | None = None,
    ) -> PlannerItemDto:
        body: dict[str, Any] = {"title": title}
        if description:
            body["description"] = description
        if due_date:
            body["dueDate"] = due_date
        if priority:
            body["priority"] = priority
        response = await self._post(token, "/planner/tasks", json=body)
        return PlannerItemDto.model_validate(response.json())

    # POST /resources/{id}/bookmark -> 204, idempotent
    async def bookmark_resource(self, token: str, resource_id: str) -> None:
        await self._post(token, f"/resources/{resource_id}/bookmark", json={})

    # POST /discussions/{id}/comments -> 201 DiscussionCommentDto
    async def post_comment(
        self, token: str, discussion_id: str, *, content: str
    ) -> DiscussionCommentDto:
        response = await self._post(
            token, f"/discussions/{discussion_id}/comments", json={"content": content}
        )
        return DiscussionCommentDto.model_validate(response.json())
