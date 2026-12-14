"""Compose the digest (Option A).

Deterministic. No LLM is involved, and that is a design choice rather than a
limitation: a digest that paraphrases can paraphrase wrongly, and the fields it
would reword are short and already student-facing ("Due today: CSC584 lab
report"). An optional reword pass exists only to shorten long titles and can be
switched off without losing the digest.
"""

from __future__ import annotations

from app.clients.personal import PersonalClient
from app.companion.models import Digest, compose
from app.companion.signals import SignalReport, collect
from app.obs.logging import LOGGER

MAX_TEXT_CHARS = 160


def build_digest(report: SignalReport) -> Digest:
    """Turn collected items into an ordered, capped digest."""
    trimmed = [
        item.__class__(
            priority=item.priority,
            text=_shorten(item.text),
            url=item.url,
            source=item.source,
            key=item.key,
            rank=item.rank,
        )
        for item in report.items
    ]
    ordered = compose(trimmed)
    return Digest(
        items=ordered,
        counts={**report.counts, "failed": len(report.failed)},
    )


async def generate(personal: PersonalClient, token: str) -> Digest:
    """One full digest for one student."""
    report = await collect(personal, token)
    if report.failed:
        LOGGER.info("digest_partial", failed=report.failed)
    return build_digest(report)


def _shorten(text: str) -> str:
    """Digest bullets are one line. Truncation keeps the prefix, which carries the
    urgency ("Overdue by 2 days: ..."), so cutting never hides that part."""
    return text if len(text) <= MAX_TEXT_CHARS else text[: MAX_TEXT_CHARS - 1] + "…"
