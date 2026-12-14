"""Response models for the personal endpoints (P3).

Same whitelist rule as the rest: only declared fields are parsed, so a new
upstream field cannot leak into a prompt or a log through this layer. Personal
data is never widened here: no email, no studentId, no tokens.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.clients.models import AuthorDto


class _Dto(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class PaginationMetaDto(_Dto):
    page: int = 1
    limit: int = 20
    total: int = 0
    totalPages: int = 0


class PlannerItemDto(_Dto):
    """One agenda row: a task, or a read-only projection of a mentoring session."""

    id: str
    sourceType: str  # TASK | MENTORING_SESSION
    title: str
    description: str | None = None
    dueDate: str | None = None
    priority: str | None = None
    status: str
    completedAt: str | None = None
    # Computed server-side in Asia/Kuala_Lumpur; the prompt tells the model to use
    # these rather than do date arithmetic itself.
    daysUntilDue: int | None = None
    isOverdue: bool = False
    editable: bool = False
    link: str | None = None


class AgendaMetaDto(_Dto):
    # `from` is a Python keyword, so the field is aliased; the wire name wins.
    from_key: str | None = Field(default=None, alias="from")
    to: str | None = None
    total: int = 0
    truncated: bool = False

    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True)


class AgendaDto(_Dto):
    data: list[PlannerItemDto] = Field(default_factory=list)
    meta: AgendaMetaDto


class NotificationDto(_Dto):
    id: str
    type: str
    title: str
    message: str
    referenceId: str | None = None
    isRead: bool = False
    createdAt: str


class NotificationListDto(_Dto):
    data: list[NotificationDto] = Field(default_factory=list)
    meta: PaginationMetaDto


class MentoringSpaceDto(_Dto):
    """`GET /mentoring/spaces`: only the caller's own spaces, with their role."""

    id: str
    status: str
    title: str
    goalSummary: str | None = None
    mentorId: str
    menteeId: str
    # Added by the service per viewer: MENTOR or MENTEE.
    role: str
    startedAt: str | None = None
    endedAt: str | None = None
    endReason: str | None = None
    mentor: AuthorDto
    mentee: AuthorDto


class AvailabilityWindowDto(_Dto):
    date: str
    weekday: int | None = None
    startTime: str
    endTime: str


class MentorAvailabilityDto(_Dto):
    windows: list[AvailabilityWindowDto] = Field(default_factory=list)
    timezone: str = "Asia/Kuala_Lumpur"
    from_key: str | None = Field(default=None, alias="from")
    to: str | None = None

    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True)
