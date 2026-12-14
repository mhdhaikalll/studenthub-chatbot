"""Digest data model (Option A).

Everything here is derived from a field the platform API returned. There is no
free-text generation: a bullet that cannot be traced to a field is a bug, not a
paraphrase.

Ordering is fixed and meaningful: overdue first, then what is due soonest, then
unread items, then new content. A student reading only the first line gets the
most urgent thing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import IntEnum
from typing import Any, Final
from zoneinfo import ZoneInfo

MAX_BULLETS: Final = 5

# Deadlines are calendar days in Asia/Kuala_Lumpur (the platform computes
# `daysUntilDue` there). The digest only uses the zone for its own timestamp and
# for the "today" fallback; it never recomputes the platform's day counts.
MYT: Final = ZoneInfo("Asia/Kuala_Lumpur")


class Priority(IntEnum):
    """Lower sorts first."""

    OVERDUE = 0
    DUE_SOON = 1
    UNREAD = 2
    NEW_CONTENT = 3


@dataclass(frozen=True, slots=True)
class DigestItem:
    priority: Priority
    text: str
    url: str | None = None
    # Machine-readable origin, for dedupe and for tests.
    source: str = ""
    key: str = ""
    # Sorting tiebreak inside a priority band: smaller is more urgent.
    rank: int = 0


@dataclass(frozen=True, slots=True)
class Digest:
    """One student's digest. Empty `items` is a valid, expected result."""

    items: tuple[DigestItem, ...] = ()
    generated_at: datetime = field(default_factory=lambda: datetime.now(MYT))
    # What the digest was built from, so a surprising result is explainable.
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return not self.items

    def to_dict(self) -> dict[str, Any]:
        return {
            "generatedAt": self.generated_at.isoformat(),
            "empty": self.empty,
            "counts": dict(self.counts),
            "items": [
                {
                    "priority": item.priority.name.lower(),
                    "text": item.text,
                    "url": item.url,
                    "source": item.source,
                }
                for item in self.items
            ],
        }


def compose(
    items: list[DigestItem], *, limit: int = MAX_BULLETS
) -> tuple[DigestItem, ...]:
    """Order by urgency, drop duplicate keys, cap the list.

    Dedupe matters because an agenda item and a notification can describe the same
    event; showing both would make the digest feel inflated.
    """
    seen: set[str] = set()
    unique: list[DigestItem] = []
    for item in items:
        marker = item.key or f"{item.source}:{item.text}"
        if marker in seen:
            continue
        seen.add(marker)
        unique.append(item)
    unique.sort(key=lambda item: (item.priority, item.rank, item.text))
    return tuple(unique[:limit])


def today() -> date:
    """Calendar day used only when a source needs a fallback; never for trust."""
    return datetime.now(MYT).date()
