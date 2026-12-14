"""Typed, read-only HTTP client for the StudentHub API.

One method per allowed endpoint in spec §2.5. There is deliberately no
`download()`: `GET /resources/:id/download` must not exist in this client or in
the tool registry (AGENTS.md §2.4), because the student pays for downloads in the
platform's own point economy.

The model never touches this class directly; tools call it with arguments the
registry already validated.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Final, TypeVar

import httpx
from pydantic import BaseModel

from app.clients.errors import (
    ToolTimedOut,
    UpstreamUnavailable,
    error_from_status,
)
from app.clients.models import (
    DiscussionCommentDto,
    DiscussionDto,
    DiscussionListDto,
    MeDto,
    MentorListDto,
    PublicProfileDto,
    ResourceDto,
    ResourceListDto,
    ResourceSummaryDto,
)

MAX_LIMIT: Final = 100

DtoT = TypeVar("DtoT", bound=BaseModel)
TAG_SLUG_MAX: Final = 24


class ResourceSort(str, Enum):
    RELEVANCE = "relevance"
    RECENT = "recent"
    POPULAR = "popular"


class DiscussionSort(str, Enum):
    RELEVANCE = "relevance"
    RECENT = "recent"
    TOP = "top"
    DISCUSSED = "discussed"


def normalize_tag(raw: str | None) -> str | None:
    """Mirror `backend-v2/src/common/tags.ts#normalizeTag`.

    The API normalises again, but sending `#Web Dev` would still be a contract
    violation (§4.4), so normalise before the request leaves this process.
    """
    if raw is None:
        return None
    slug = raw.strip().lstrip("#").lower()
    slug = "-".join(part for part in slug.replace("_", "-").split() if part)
    while "--" in slug:
        slug = slug.replace("--", "-")
    slug = "".join(ch for ch in slug if ch.isalnum() or ch == "-")
    slug = slug.strip("-")[:TAG_SLUG_MAX].rstrip("-")
    return slug or None


def _clamp_limit(limit: int | None, default: int) -> int:
    if limit is None:
        return default
    return max(1, min(limit, MAX_LIMIT))


class StudentHubClient:
    def __init__(self, http: httpx.AsyncClient, base_url: str, timeout: float) -> None:
        self._http = http
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    async def get_typed(
        self,
        token: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        model: type[DtoT],
    ) -> DtoT:
        """Authenticated GET parsed into `model`. Used by the personal routes (P3)."""
        return await self._get(token, path, params=params, model=model)

    async def get_list(
        self, token: str, path: str, *, params: dict[str, Any] | None = None
    ) -> list[Any]:
        """Authenticated GET returning a bare JSON array (space lists, mentor cards)."""
        response = await self._get_raw(token, path, params=params)
        raw: Any = response.json()
        if not isinstance(raw, list):
            raise ValueError(f"{path} did not return an array")
        return raw

    async def _get(
        self,
        token: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        model: type[DtoT],
    ) -> DtoT:
        clean = {k: v for k, v in (params or {}).items() if v is not None}
        headers = {"Authorization": f"Bearer {token}"}
        try:
            response = await self._http.get(
                f"{self._base_url}{path}",
                params=clean,
                headers=headers,
                timeout=self._timeout,
            )
        except httpx.TimeoutException as exc:
            raise ToolTimedOut(None, detail=f"timeout on {path}") from exc
        except httpx.HTTPError as exc:
            raise UpstreamUnavailable(
                None, detail=f"transport error on {path}"
            ) from exc

        if response.status_code >= 400:
            raise error_from_status(response.status_code, _json_or_none(response))
        return model.model_validate(response.json())

    async def _get_raw(
        self, token: str, path: str, *, params: dict[str, Any] | None = None
    ) -> httpx.Response:
        clean = {k: v for k, v in (params or {}).items() if v is not None}
        headers = {"Authorization": f"Bearer {token}"}
        try:
            response = await self._http.get(
                f"{self._base_url}{path}",
                params=clean,
                headers=headers,
                timeout=self._timeout,
            )
        except httpx.TimeoutException as exc:
            raise ToolTimedOut(None, detail=f"timeout on {path}") from exc
        except httpx.HTTPError as exc:
            raise UpstreamUnavailable(
                None, detail=f"transport error on {path}"
            ) from exc
        if response.status_code >= 400:
            raise error_from_status(response.status_code, _json_or_none(response))
        return response

    # ---- Read: public (token still sent for per-viewer state) ----

    async def list_resources(
        self,
        token: str,
        *,
        q: str | None = None,
        category: str | None = None,
        course_code: str | None = None,
        uploader: str | None = None,
        file_type: str | None = None,
        tag: str | None = None,
        sort: ResourceSort = ResourceSort.RELEVANCE,
        page: int = 1,
        limit: int = 20,
    ) -> ResourceListDto:
        return await self._get(
            token,
            "/resources",
            params={
                "q": q,
                "category": category,
                "courseCode": course_code,
                "uploader": uploader,
                "fileType": file_type,
                "tag": normalize_tag(tag),
                "sort": sort.value,
                "page": max(1, page),
                "limit": _clamp_limit(limit, 20),
            },
            model=ResourceListDto,
        )

    async def get_resource(self, token: str, resource_id: str) -> ResourceDto:
        return await self._get(token, f"/resources/{resource_id}", model=ResourceDto)

    async def get_resource_summary(
        self, token: str, resource_id: str
    ) -> ResourceSummaryDto:
        """Bounded excerpt of the stored text (P2 backend route).

        Authenticated: this is the only route that reads `extractedText`, and it
        never returns file bytes, so it cannot substitute for a paid download.
        """
        return await self._get(
            token, f"/resources/{resource_id}/summary", model=ResourceSummaryDto
        )

    async def list_discussions(
        self,
        token: str,
        *,
        q: str | None = None,
        category: str | None = None,
        course_code: str | None = None,
        author: str | None = None,
        tag: str | None = None,
        sort: DiscussionSort = DiscussionSort.RELEVANCE,
        page: int = 1,
        limit: int = 20,
    ) -> DiscussionListDto:
        return await self._get(
            token,
            "/discussions",
            params={
                "q": q,
                "category": category,
                "courseCode": course_code,
                "author": author,
                "tag": normalize_tag(tag),
                "sort": sort.value,
                "page": max(1, page),
                "limit": _clamp_limit(limit, 20),
            },
            model=DiscussionListDto,
        )

    async def get_discussion(self, token: str, discussion_id: str) -> DiscussionDto:
        return await self._get(
            token, f"/discussions/{discussion_id}", model=DiscussionDto
        )

    async def get_discussion_comments(
        self, token: str, discussion_id: str
    ) -> list[DiscussionCommentDto]:
        response = await self._get_raw(token, f"/discussions/{discussion_id}/comments")
        raw: Any = response.json()
        return [DiscussionCommentDto.model_validate(item) for item in raw]

    async def find_mentors(
        self,
        token: str,
        *,
        expertise: str | None = None,
        course: str | None = None,
        program: str | None = None,
        search: str | None = None,
        level: str | None = None,
        has_capacity: bool | None = None,
        sort: str | None = None,
        page: int = 1,
        limit: int = 10,
    ) -> MentorListDto:
        return await self._get(
            token,
            "/mentors",
            params={
                "expertise": normalize_tag(expertise),
                "course": course,
                "program": program,
                "search": search,
                "level": level,
                "hasCapacity": _bool_param(has_capacity),
                "sort": sort,
                "page": max(1, page),
                "limit": _clamp_limit(limit, 10),
            },
            model=MentorListDto,
        )

    async def get_mentor(self, token: str, user_id: str) -> httpx.Response:
        return await self._get_raw(token, f"/mentors/{user_id}")

    async def get_public_profile(self, token: str, user_id: str) -> PublicProfileDto:
        return await self._get(token, f"/users/{user_id}", model=PublicProfileDto)

    async def get_banner(self) -> Any:
        """`GET /` — the platform banner, used as the readiness probe."""
        try:
            response = await self._http.get(f"{self._base_url}/", timeout=self._timeout)
        except httpx.HTTPError as exc:
            raise UpstreamUnavailable(None, detail="banner probe failed") from exc
        if response.status_code >= 400:
            raise error_from_status(response.status_code, _json_or_none(response))
        return response

    # ---- Read: authenticated, caller-scoped ----

    async def get_me(self, token: str) -> MeDto:
        return await self._get(token, "/users/me", model=MeDto)


def _bool_param(value: bool | None) -> str | None:
    if value is None:
        return None
    return "true" if value else "false"


def _json_or_none(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


__all__ = [
    "DiscussionSort",
    "ResourceSort",
    "StudentHubClient",
    "normalize_tag",
]
