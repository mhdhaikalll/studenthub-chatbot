"""Citation enforcement (spec 7.6 rule 2).

Tool results are already the only source of `citation` events, so an invented
citation cannot be *emitted*. What can still happen is the reply *talking about*
an item that was never returned: a made-up resource id, a `/resources/<uuid>` link
the model constructed, or a course code it hallucinated.

This scan runs on the final answer text, before `done`, and:

- records how many references were unbacked (`citation_unbacked` log + metric),
- lets the caller decide to withhold the text.

It never rewrites the model's prose. Silently editing an answer would make the
transcript lie about what the model said; surfacing the violation is honest and
is what the eval gate checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Final

# /resources/<uuid>, /discussions/<uuid>, /mentors/<uuid>
_LINK_RE: Final = re.compile(
    r"/(resources|discussions|mentors)/"
    r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
)
# A bare uuid in the prose is a claim about a specific object too.
_UUID_RE: Final = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
# Course codes as the platform writes them (three letters, three digits, optional
# letter suffix), e.g. CSC584, CSC510, MAT421.
_COURSE_RE: Final = re.compile(r"\b[A-Z]{3}\d{3}[A-Z]?\b")


@dataclass
class CitationAudit:
    allowed_ids: set[str] = field(default_factory=set)
    allowed_courses: set[str] = field(default_factory=set)
    unbacked_ids: list[str] = field(default_factory=list)
    unbacked_courses: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not self.unbacked_ids and not self.unbacked_courses

    def to_log(self) -> dict[str, object]:
        # Ids only: course codes and ids are not personal data, prose is never logged.
        return {
            "unbacked_ids": len(self.unbacked_ids),
            "unbacked_courses": len(self.unbacked_courses),
        }


def audit(
    answer: str,
    *,
    allowed_ids: set[str],
    allowed_courses: set[str],
) -> CitationAudit:
    """Compare id/course references in the answer against what tools returned.

    `allowed_courses` may be empty: when no tool returned a course code the check
    is skipped rather than flagging every code the user themselves typed.
    """
    result = CitationAudit(
        allowed_ids=set(allowed_ids), allowed_courses=set(allowed_courses)
    )
    if not answer:
        return result

    normalised_ids = {value.lower() for value in allowed_ids}

    for match in _LINK_RE.finditer(answer):
        object_id = match.group(2).lower()
        if object_id not in normalised_ids:
            result.unbacked_ids.append(object_id)

    for match in _UUID_RE.finditer(answer):
        object_id = match.group(0).lower()
        if object_id not in normalised_ids and object_id not in result.unbacked_ids:
            result.unbacked_ids.append(object_id)

    if allowed_courses:
        known = {value.upper() for value in allowed_courses}
        for match in _COURSE_RE.finditer(answer):
            code = match.group(0).upper()
            if code not in known and code not in result.unbacked_courses:
                result.unbacked_courses.append(code)

    return result


def should_withhold(result: CitationAudit) -> bool:
    """A fabricated id is a hard failure; a stray course code is only a warning."""
    return bool(result.unbacked_ids)
