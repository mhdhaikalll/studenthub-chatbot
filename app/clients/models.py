"""Response models for the allowed read endpoints (spec §2.6).

Every model parses only the fields the bot may forward. Pydantic's default is to
ignore unknown keys, which is the whitelist behaviour §6.5 requires: a new
upstream field never reaches the model unless it is declared here.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Dto(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class AuthorDto(_Dto):
    id: str
    fullName: str
    avatarUrl: str | None = None


class CountsDto(_Dto):
    bookmarks: int = 0
    downloads: int = 0


class ResourceDto(_Dto):
    id: str
    title: str
    description: str | None = None
    fileName: str
    fileType: str
    fileSize: int
    courseCode: str | None = None
    category: str
    tags: list[str] = Field(default_factory=list)
    createdAt: str
    updatedAt: str
    uploaderId: str
    uploader: AuthorDto
    # Pydantic drops underscore-prefixed attributes, so the upstream `_count`
    # object is mapped onto `counts` before validation.
    counts: CountsDto
    downloadCost: int
    viewerHasAccess: bool
    viewerHasBookmarked: bool
    matchScore: float | None = None

    @model_validator(mode="before")
    @classmethod
    def _map_count(cls, data: object) -> object:
        if isinstance(data, dict) and "_count" in data and "counts" not in data:
            data = {**data, "counts": data["_count"]}
        return data


class ResourceSummaryDto(_Dto):
    """`GET /resources/{id}/summary`: excerpt only, never file bytes or storage keys."""

    id: str
    title: str
    excerpt: str = ""
    truncated: bool = False


class RankedPaginationMetaDto(_Dto):
    page: int
    limit: int
    total: int
    totalPages: int
    personalized: bool
    candidateWindow: int
    truncated: bool


class PaginationMetaDto(_Dto):
    page: int
    limit: int
    total: int
    totalPages: int


class ResourceListDto(_Dto):
    data: list[ResourceDto]
    meta: RankedPaginationMetaDto


class DiscussionDto(_Dto):
    id: str
    title: str
    content: str
    category: str
    courseCode: str | None = None
    tags: list[str] = Field(default_factory=list)
    score: int
    commentCount: int
    createdAt: str
    updatedAt: str
    authorId: str
    author: AuthorDto
    viewerVote: int
    viewerHasVoted: bool
    matchScore: float | None = None


class DiscussionListDto(_Dto):
    data: list[DiscussionDto]
    meta: RankedPaginationMetaDto


class DiscussionCommentDto(_Dto):
    id: str
    content: str
    createdAt: str
    updatedAt: str
    authorId: str
    author: AuthorDto


class PublicProfileDto(_Dto):
    id: str
    fullName: str
    studentId: str
    program: str
    yearOfStudy: int
    bio: str | None = None
    avatarUrl: str | None = None
    interest: list[str] = Field(default_factory=list)
    createdAt: str


class MeDto(PublicProfileDto):
    email: str
    role: str
    isEmailVerified: bool
    points: int
    updatedAt: str


class MentorListMetaDto(_Dto):
    page: int
    limit: int
    total: int
    totalPages: int
    personalized: bool
    candidateWindow: int
    # `/mentors` omits `truncated`; `/mentors/recommended` always includes it.
    truncated: bool = False


class MentorCardDto(_Dto):
    """The card `mentoring-profile.service.ts#card` returns for `/mentors*`."""

    id: str
    userId: str
    expertise: list[str] = Field(default_factory=list)
    description: str = ""
    availability: str | None = None
    level: str | None = None
    courseCodes: list[str] = Field(default_factory=list)
    maxMentees: int | None = None
    isActive: bool | None = None
    ratingAvg: float | None = None
    ratingCount: int | None = None
    sessionsHeld: int | None = None
    completedMentorships: int | None = None
    responseHours: float | None = None
    mentor: AuthorDto
    role: str = "MENTOR"
    matchScore: float | None = None


class MentorListDto(_Dto):
    # `/mentors` returns `personalized: false, candidateWindow: 0` and no
    # `truncated`; `/mentors/recommended` returns `personalized: true`.
    data: list[MentorCardDto]
    meta: MentorListMetaDto
