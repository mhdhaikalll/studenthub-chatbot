"""Pulls the corpus from the platform API: resource list pages, then summaries.

The ingest process reads the same `/resources/{id}/summary` route the chat uses,
so the index and the on-demand fetch share one permission model (spec 7.2). Only
text is ever fetched: no file bytes, no download route.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

from app.clients.studenthub import ResourceSort, StudentHubClient


@dataclass(frozen=True, slots=True)
class ResourceSummary:
    id: str
    title: str
    excerpt: str
    truncated: bool
    course_code: str | None
    category: str
    tags: list[str]


async def iter_resources(
    client: StudentHubClient, token: str, *, page_limit: int = 100
) -> AsyncIterator[list[dict[str, object]]]:
    """Yield one page at a time so a large corpus is never held in memory."""
    page = 1
    while True:
        listing = await client.list_resources(
            token, sort=ResourceSort.RECENT, page=page, limit=page_limit
        )
        if not listing.data:
            return
        yield [resource.model_dump() for resource in listing.data]
        if page >= listing.meta.totalPages:
            return
        page += 1


async def fetch_summary(
    client: StudentHubClient, token: str, resource: dict[str, object]
) -> ResourceSummary:
    resource_id = str(resource["id"])
    summary = await client.get_resource_summary(token, resource_id)
    return ResourceSummary(
        id=resource_id,
        title=summary.title or str(resource.get("title") or "Untitled"),
        excerpt=summary.excerpt,
        truncated=summary.truncated,
        course_code=_optional_str(resource.get("courseCode")),
        category=str(resource.get("category") or ""),
        tags=[str(tag) for tag in _as_list(resource.get("tags"))],
    )


def _as_list(value: object) -> list[object]:
    return list(value) if isinstance(value, list) else []


def _optional_str(value: object) -> str | None:
    return str(value) if isinstance(value, str) and value else None
