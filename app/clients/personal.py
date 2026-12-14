"""P3: the caller's own data. One method per personal endpoint (spec 2.5).

Every call carries the caller's bearer and is scoped by it upstream, so another
student's data is not addressable: no method takes a user id. The one exception
is `mentor_availability`, whose id is a *mentor's public schedule*, never private
account data.
"""

from __future__ import annotations

from app.clients.models import MeDto, MentorCardDto, ResourceListDto
from app.clients.personal_models import (
    AgendaDto,
    MentorAvailabilityDto,
    MentoringSpaceDto,
    NotificationListDto,
)
from app.clients.studenthub import ResourceSort, StudentHubClient

MAX_AVAILABILITY_DAYS = 62  # the API's own cap


class PersonalClient:
    """Read-only personal routes, kept apart from the public catalogue client."""

    def __init__(self, base: StudentHubClient) -> None:
        self._base = base

    # `GET /users/me`
    async def get_me(self, token: str) -> MeDto:
        return await self._base.get_me(token)

    # `GET /resources`: the public catalogue, with the caller's token so per-viewer
    # fields (viewerHasAccess) are correct. Used by the digest for "new for you".
    async def list_resources(
        self,
        token: str,
        *,
        q: str | None = None,
        tag: str | None = None,
        course_code: str | None = None,
        category: str | None = None,
        sort: ResourceSort = ResourceSort.RELEVANCE,
        limit: int = 10,
    ) -> ResourceListDto:
        return await self._base.list_resources(
            token,
            q=q,
            tag=tag,
            course_code=course_code,
            category=category,
            sort=sort,
            limit=limit,
        )

    # `GET /planner/agenda`: defaults to the last 7 / next 30 days upstream.
    async def my_agenda(
        self, token: str, *, from_key: str | None = None, to: str | None = None
    ) -> AgendaDto:
        return await self._base.get_typed(
            token,
            "/planner/agenda",
            params={"from": from_key, "to": to},
            model=AgendaDto,
        )

    # `GET /notifications`
    async def my_notifications(
        self,
        token: str,
        *,
        page: int = 1,
        limit: int = 20,
        unread_only: bool = False,
    ) -> NotificationListDto:
        return await self._base.get_typed(
            token,
            "/notifications",
            params={
                "page": max(1, page),
                "limit": max(1, min(limit, 50)),
                # The API's parameter is `unreadOnly`; `isRead` is an unknown key
                # and the DTO rejects it with a 400.
                "unreadOnly": "true" if unread_only else None,
            },
            model=NotificationListDto,
        )

    # `GET /mentoring/spaces`: a bare array, already filtered to the caller.
    async def my_mentoring(
        self, token: str, *, status: str | None = "ACTIVE"
    ) -> list[MentoringSpaceDto]:
        raw = await self._base.get_list(
            token, "/mentoring/spaces", params={"status": status}
        )
        return [MentoringSpaceDto.model_validate(item) for item in raw]

    # `GET /mentors/recommended`: ranked by the platform; a bare array of cards.
    async def recommend_mentors(
        self,
        token: str,
        *,
        limit: int = 5,
        course_code: str | None = None,
        topic: str | None = None,
    ) -> list[MentorCardDto]:
        cards = await self._base.get_list(
            token,
            "/mentors/recommended",
            params={
                "limit": max(1, min(limit, 20)),
                "courseCode": course_code,
                "topic": topic,
            },
        )
        return [MentorCardDto.model_validate(card) for card in cards]

    # `GET /mentors/{id}/availability`: public schedule, still auth-gated upstream.
    async def mentor_availability(
        self,
        token: str,
        user_id: str,
        *,
        from_key: str | None = None,
        to: str | None = None,
    ) -> MentorAvailabilityDto:
        return await self._base.get_typed(
            token,
            f"/mentors/{user_id}/availability",
            params={"from": from_key, "to": to},
            model=MentorAvailabilityDto,
        )
