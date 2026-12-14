"""Keyword-mode retrieval (Option: no embedding provider).

Semantic search is better at "the file that argues X"; keyword search with the
platform's own filters is better at what students actually type ("CSC584 notes",
"database", a tag). This module makes the second as strong as it can be without a
vector store:

1. the question is turned into a **plan** (course code, tag, keywords) rather than
   sent as a sentence,
2. three content types are searched, not just resources,
3. results from several queries are merged with reciprocal rank fusion, so a hit
   that appears in two of them ranks first.

Everything here is bounded: a fixed number of upstream calls per turn, so one
question cannot turn into a burst against the platform's throttle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from app.clients.studenthub import (
    DiscussionSort,
    ResourceSort,
    StudentHubClient,
)
from app.obs.logging import LOGGER
from app.retrieval.lexical import LexicalStore
from app.retrieval.query import QueryPlan, plan_query, tag_candidates
from app.retrieval.search import Hit, rrf

MAX_HITS: Final = 6
SNIPPET_CHARS: Final = 1200
RESOURCE_LIMIT: Final = 8
DISCUSSION_LIMIT: Final = 5
MENTOR_LIMIT: Final = 4


@dataclass(frozen=True, slots=True)
class KeywordOutcome:
    hits: list[Hit]
    plan: QueryPlan
    # Per-source counts, so a thin result is explainable rather than mysterious.
    counts: dict[str, int]
    # True when a configured content index could not be searched.
    lexical_failed: bool = False


async def search(
    client: StudentHubClient,
    token: str,
    question: str,
    *,
    max_hits: int = MAX_HITS,
    lexical: LexicalStore | None = None,
) -> KeywordOutcome:
    """Search the catalogue, threads and mentors for one question."""
    plan = plan_query(question)
    if plan.is_empty:
        return KeywordOutcome(hits=[], plan=plan, counts={})

    ranked_lists: list[list[str]] = []
    by_key: dict[str, Hit] = {}
    counts: dict[str, int] = {}

    resource_hits, resource_ranks = await _resources(client, token, plan)
    counts["resources"] = len(resource_hits)
    for hit in resource_hits:
        by_key[f"resource:{hit.id}"] = hit
    if resource_ranks:
        ranked_lists.append(resource_ranks)

    lexical_failed = False
    if lexical is not None:
        content_hits, content_ranks, lexical_failed = await _content(
            lexical, question, plan
        )
        counts["content"] = len(content_hits)
        # Same key as a metadata hit for the same file: RRF counts it twice, and
        # the content hit (which carries the matching passage) replaces the text.
        for hit in content_hits:
            by_key[f"resource:{hit.id}"] = hit
        if content_ranks:
            ranked_lists.append(content_ranks)

    discussion_hits, discussion_ranks = await _discussions(client, token, plan)
    counts["discussions"] = len(discussion_hits)
    for hit in discussion_hits:
        by_key[f"discussion:{hit.id}"] = hit
    if discussion_ranks:
        ranked_lists.append(discussion_ranks)

    # Mentors only when the question is plausibly about people, or carries a topic
    # tag. Searching mentors for "notes about X" wastes an upstream call and
    # returns noise.
    if plan.tag or _looks_like_mentor_question(question):
        mentor_hits, mentor_ranks = await _mentors(client, token, plan)
        counts["mentors"] = len(mentor_hits)
        for hit in mentor_hits:
            by_key[f"mentor:{hit.id}"] = hit
        if mentor_ranks:
            ranked_lists.append(mentor_ranks)

    # RRF over the per-source ranked lists. Keys are kind-prefixed, so a
    # resource and a discussion sharing a uuid can never collide.
    scores = rrf(ranked_lists) if ranked_lists else {}
    ordered = sorted(
        by_key.values(),
        key=lambda hit: scores.get(_hit_key(hit), 0.0),
        reverse=True,
    )

    return KeywordOutcome(
        hits=ordered[:max_hits],
        plan=plan,
        counts=counts,
        lexical_failed=lexical_failed,
    )


async def _content(
    lexical: LexicalStore, question: str, plan: QueryPlan
) -> tuple[list[Hit], list[str], bool]:
    """Files whose *text* matches, which title/description search cannot see."""
    try:
        found = await lexical.search(question, course_code=plan.course_code)
    except Exception as exc:
        LOGGER.info("lexical_search_failed", error_type=type(exc).__name__)
        return [], [], True
    hits: list[Hit] = []
    for item in found:
        parts = []
        if item.summary_text:
            parts.append("[auto-generated summary]\n" + item.summary_text)
        if item.snippet:
            parts.append("[matching passage]\n" + item.snippet)
        hits.append(
            Hit(
                kind="resource",
                id=item.resource_id,
                title=item.title,
                text="\n".join(parts)[:SNIPPET_CHARS],
                url=f"/resources/{item.resource_id}",
                course_code=item.course_code,
                truncated=item.truncated,
            )
        )
    return hits, [f"resource:{hit.id}" for hit in hits], False


async def _resources(
    client: StudentHubClient, token: str, plan: QueryPlan
) -> tuple[list[Hit], list[str]]:
    """Resources: exact filters first, widened only when they matched nothing.

    Structured filters (course code, tag) are exact, so their results are the top
    rank. A keyword-only retry exists for one case: a filter combination that found
    nothing at all, such as a mistyped course code. It is skipped otherwise, because
    the same request twice costs an upstream call and buys nothing.
    """
    hits: list[Hit] = []
    ranked: list[str] = []
    seen: set[str] = set()

    has_filter = bool(plan.course_code or plan.tag)
    # Tags are an exact filter upstream and the data uses both "database" and
    # "databases", so every candidate is tried before giving up on the tag.
    candidates: list[str | None] = list(tag_candidates(plan.tag)) or [None]
    for tag in candidates:
        await _fetch_resources(
            client,
            token,
            {"course_code": plan.course_code, "tag": tag, "q": plan.q},
            hits,
            ranked,
            seen,
        )
        if hits:
            break
    if has_filter and not hits and plan.q:
        await _fetch_resources(client, token, {"q": plan.q}, hits, ranked, seen)
    return hits, ranked


async def _fetch_resources(
    client: StudentHubClient,
    token: str,
    params: dict[str, str | None],
    hits: list[Hit],
    ranked: list[str],
    seen: set[str],
) -> None:
    """One resource request, appending new hits in place."""
    if not any(value for value in params.values()):
        return
    try:
        page = await client.list_resources(
            token,
            q=params.get("q"),
            course_code=params.get("course_code"),
            tag=params.get("tag"),
            sort=ResourceSort.RECENT,
            limit=RESOURCE_LIMIT,
        )
    except Exception as exc:
        LOGGER.info("keyword_resources_failed", error_type=type(exc).__name__)
        return
    for item in page.data:
        if item.id in seen:
            continue
        seen.add(item.id)
        ranked.append(f"resource:{item.id}")
        hits.append(
            Hit(
                kind="resource",
                id=item.id,
                title=item.title,
                text=_resource_text(item),
                url=f"/resources/{item.id}",
                course_code=item.courseCode,
            )
        )
        if len(hits) >= RESOURCE_LIMIT:
            return


async def _discussions(
    client: StudentHubClient, token: str, plan: QueryPlan
) -> tuple[list[Hit], list[str]]:
    """Threads, which often hold the answer a resource search misses."""
    hits: list[Hit] = []
    ranked: list[str] = []
    try:
        page = await client.list_discussions(
            token,
            q=plan.q,
            course_code=plan.course_code,
            tag=plan.tag,
            sort=DiscussionSort.RECENT,
            limit=DISCUSSION_LIMIT,
        )
    except Exception as exc:
        LOGGER.info("keyword_discussions_failed", error_type=type(exc).__name__)
        return hits, ranked
    for item in page.data:
        ranked.append(f"discussion:{item.id}")
        hits.append(
            Hit(
                kind="discussion",
                id=item.id,
                title=item.title,
                text=item.content[:SNIPPET_CHARS],
                url=f"/discussions/{item.id}",
                course_code=item.courseCode,
            )
        )
    return hits, ranked


async def _mentors(
    client: StudentHubClient, token: str, plan: QueryPlan
) -> tuple[list[Hit], list[str]]:
    hits: list[Hit] = []
    ranked: list[str] = []
    try:
        page = await client.find_mentors(
            token,
            expertise=plan.tag,
            course=plan.course_code,
            search=plan.q,
            has_capacity=True,
            limit=MENTOR_LIMIT,
        )
    except Exception as exc:
        LOGGER.info("keyword_mentors_failed", error_type=type(exc).__name__)
        return hits, ranked
    for card in page.data:
        ranked.append(f"mentor:{card.userId}")
        hits.append(
            Hit(
                kind="mentor",
                id=card.userId,
                title=card.mentor.fullName,
                text=_mentor_text(card),
                url=f"/mentors/{card.userId}",
            )
        )
    return hits, ranked


MENTOR_CUES: Final = (
    "mentor",
    "mentors",
    "mentoring",
    "tutor",
    "who can",
    "who could",
    "who should",
    "help me with",
    "expert",
    "advice",
)


def _looks_like_mentor_question(question: str) -> bool:
    lowered = question.lower()
    return any(cue in lowered for cue in MENTOR_CUES)


def _resource_text(item: object) -> str:
    description = getattr(item, "description", None) or ""
    tags = getattr(item, "tags", None) or []
    course = getattr(item, "courseCode", None) or ""
    parts = [description]
    if course:
        parts.append(f"Course: {course}")
    if tags:
        parts.append("Tags: " + ", ".join(str(tag) for tag in tags))
    file_type = getattr(item, "fileType", None)
    if file_type:
        parts.append(f"Type: {file_type}")
    return "\n".join(part for part in parts if part)[:SNIPPET_CHARS]


def _mentor_text(card: object) -> str:
    expertise = ", ".join(getattr(card, "expertise", []) or [])
    courses = ", ".join(getattr(card, "courseCodes", []) or [])
    level = getattr(card, "level", None) or ""
    return f"Expertise: {expertise}\nCourses: {courses}\nLevel: {level}"[:SNIPPET_CHARS]


def _hit_key(hit: Hit) -> str:
    return f"{hit.kind}:{hit.id}"
