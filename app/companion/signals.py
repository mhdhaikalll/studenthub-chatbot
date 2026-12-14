"""Where the digest gets its content: four bounded reads of the student's account.

Each collector:
- returns `DigestItem`s traced to fields the API returned,
- never raises (a failing source contributes nothing, and says so in `counts`),
- never invents urgency: no item means no item.

The platform already computes the hard parts (`daysUntilDue`, `isOverdue`,
`matchScore`), so this module does no date arithmetic and no ranking maths.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final

from app.clients.personal import PersonalClient
from app.companion.models import DigestItem, Priority, today
from app.obs.logging import LOGGER

DUE_WINDOW_DAYS: Final = 7
MAX_AGENDA_ITEMS: Final = 3
MAX_NOTIFICATIONS: Final = 2
MAX_NEW_CONTENT: Final = 2


@dataclass
class SignalReport:
    items: list[DigestItem]
    counts: dict[str, int]
    failed: list[str]


async def agenda_signals(
    personal: PersonalClient, token: str, *, window_days: int = DUE_WINDOW_DAYS
) -> list[DigestItem]:
    """Overdue first, then whatever is due inside the window.

    `daysUntilDue` and `isOverdue` come from the platform, so a deadline is never
    mis-stated by timezone drift here.
    """
    start = today()
    end = start + timedelta(days=window_days)
    agenda = await personal.my_agenda(
        token, from_key=start.isoformat(), to=end.isoformat()
    )
    items: list[DigestItem] = []
    for row in agenda.data:
        if row.status.upper() in {"COMPLETED", "DONE", "CANCELLED"}:
            continue
        days = row.daysUntilDue
        if days is None:
            continue
        if row.isOverdue:
            overdue_by = abs(days)
            items.append(
                DigestItem(
                    priority=Priority.OVERDUE,
                    text=_overdue_text(row.title, overdue_by),
                    url=row.link or "/planner",
                    source="agenda",
                    key=f"agenda:{row.id}",
                    rank=overdue_by,
                )
            )
        elif 0 <= days <= window_days:
            items.append(
                DigestItem(
                    priority=Priority.DUE_SOON,
                    text=_due_text(row.title, days),
                    url=row.link or "/planner",
                    source="agenda",
                    key=f"agenda:{row.id}",
                    rank=days,
                )
            )
    return items[:MAX_AGENDA_ITEMS]


async def notification_signals(
    personal: PersonalClient, token: str, *, since: datetime | None = None
) -> list[DigestItem]:
    """Unread notifications the student has not been told about already."""
    page = await personal.my_notifications(token, limit=20, unread_only=True)
    items: list[DigestItem] = []
    for note in page.data:
        if note.isRead:
            continue
        if since is not None:
            raised = _parse_time(note.createdAt)
            if raised is not None and raised < since:
                continue
        items.append(
            DigestItem(
                priority=Priority.UNREAD,
                # Title only: the digest never repeats a notification body.
                text=f"{note.title}",
                url=_notification_url(note.type, note.referenceId),
                source="notifications",
                key=f"notification:{note.id}",
            )
        )
    return items[:MAX_NOTIFICATIONS]


async def mentoring_signals(personal: PersonalClient, token: str) -> list[DigestItem]:
    """Active mentoring spaces whose partner is waiting on the student."""
    spaces = await personal.my_mentoring(token, status="ACTIVE")
    items: list[DigestItem] = []
    for space in spaces[:MAX_NOTIFICATIONS]:
        partner = (
            space.mentee.fullName if space.role == "MENTOR" else space.mentor.fullName
        )
        items.append(
            DigestItem(
                priority=Priority.UNREAD,
                text=f"Mentoring session active with {partner} — {space.title}",
                # The frontend route; the platform's own agenda links use it too
                # (backend-v2 planner.service.ts).
                url=f"/mentoring/spaces/{space.id}",
                source="mentoring",
                key=f"space:{space.id}",
            )
        )
    return items


async def new_content_signals(
    personal: PersonalClient,
    token: str,
    *,
    since: datetime | None = None,
) -> list[DigestItem]:
    """Resources matching the student's own interests, uploaded recently.

    Uses the platform's `sort=recent` plus a tag filter built from the student's
    own interests. No embeddings are involved, so this works in a keyword-only
    deployment.
    """
    from app.clients.studenthub import ResourceSort, normalize_tag

    tags = [
        tag
        for tag in (
            normalize_tag(raw) for raw in (await personal.get_me(token)).interest
        )
        if tag
    ]
    items: list[DigestItem] = []
    seen: set[str] = set()
    for tag in tags[:3]:
        page = await personal.list_resources(
            token, tag=tag, sort=ResourceSort.RECENT, limit=5
        )
        for resource in page.data:
            if resource.id in seen:
                continue
            created = _parse_time(resource.createdAt)
            if since is not None and created is not None and created < since:
                continue
            seen.add(resource.id)
            items.append(
                DigestItem(
                    priority=Priority.NEW_CONTENT,
                    text=f"New in {tag}: {resource.title}",
                    url=f"/resources/{resource.id}",
                    source="content",
                    key=f"resource:{resource.id}",
                )
            )
            if len(items) >= MAX_NEW_CONTENT:
                return items
    return items


async def collect(
    personal: PersonalClient, token: str, *, since: datetime | None = None
) -> SignalReport:
    """Run every collector, isolating failures.

    One broken source must not cost the student their whole digest, and the
    failure is recorded so `/readyz`/logs can show which source is unhealthy.
    """
    items: list[DigestItem] = []
    counts: dict[str, int] = {}
    failed: list[str] = []

    for name, coro in (
        ("agenda", agenda_signals(personal, token)),
        ("notifications", notification_signals(personal, token, since=since)),
        ("mentoring", mentoring_signals(personal, token)),
        ("content", new_content_signals(personal, token, since=since)),
    ):
        try:
            produced = await coro
        except Exception as exc:
            failed.append(name)
            LOGGER.warning(
                "digest_source_failed", source=name, error_type=type(exc).__name__
            )
            continue
        counts[name] = len(produced)
        items.extend(produced)

    return SignalReport(items=items, counts=counts, failed=failed)


def _overdue_text(title: str, days: int) -> str:
    unit = "day" if days == 1 else "days"
    return f"Overdue by {days} {unit}: {title}"


def _due_text(title: str, days: int) -> str:
    if days == 0:
        return f"Due today: {title}"
    if days == 1:
        return f"Due tomorrow: {title}"
    return f"Due in {days} days: {title}"


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


# Notification type -> frontend route. Mirrors `destinationFor` in
# frontend-v3/src/lib/notifications-api.ts (the frontend's deep-link table) for a
# non-admin viewer; keep the two in step. `{ref}` is the notification's
# `referenceId`. Types not listed (SYSTEM, DIRECT_MESSAGE, REPORT) link nowhere.
_NOTIFICATION_ROUTES: Final[dict[str, str]] = {
    "DISCUSSION_COMMENT": "/discussions/{ref}",
    "MENTORING_REQUEST": "/mentoring/requests/{ref}",
    "MENTORING_DECISION": "/mentoring/requests/{ref}",
    "MENTORING_SUGGESTION": "/mentoring/requests/{ref}",
    # The reference is a session id or a space id depending on the producer, so
    # these open the space list rather than claim a page they cannot verify.
    "MENTORING_SESSION": "/mentoring/spaces",
    "MENTORING_CLOSED": "/mentoring/spaces",
    "MENTORING_BADGE": "/mentoring/spaces",
    "MENTORING_REPORT": "/mentoring/safety",
    "WORKSPACE_INVITATION": "/workspaces/{ref}",
    "WORKSPACE_ACTIVITY": "/workspaces/{ref}",
    "PLANNER_REMINDER": "/planner/tasks/{ref}",
    "BADGE": "/profile?tab=badges",
}


def _notification_url(kind: str, reference_id: str | None) -> str | None:
    """Only links the platform's own notification types are known to mean."""
    if not reference_id:
        return None
    route = _NOTIFICATION_ROUTES.get(kind.upper())
    return route.format(ref=reference_id) if route else None
