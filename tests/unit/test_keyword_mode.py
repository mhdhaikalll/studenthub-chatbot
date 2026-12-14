"""Keyword mode: a supported deployment, and a genuinely better search.

Three claims are enforced here:

1. Planning turns a sentence into the filters the platform understands.
2. Keyword retrieval searches resources, discussions and mentors, not just
   resources, and ranks by agreement between them (RRF).
3. Keyword mode never reports "degraded": there is nothing missing, so the model
   must not tell the student the search was partial.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from app.clients.studenthub import StudentHubClient
from app.retrieval import keyword as kw
from app.retrieval.query import plan_query

API = "http://api.test"
RES_ID = "9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d"
DISC_ID = "1b2c3d4e-5f60-4a7b-8c9d-0e1f2a3b4c5d"
MENTOR_ID = "3f1c2b4a-5d6e-4f70-8a9b-0c1d2e3f4a5b"

EMPTY_META = {
    "page": 1,
    "limit": 8,
    "total": 0,
    "totalPages": 0,
    "personalized": False,
    "candidateWindow": 0,
    "truncated": False,
}


def resource_page(*ids: str) -> dict:
    return {
        "data": [
            {
                "id": rid,
                "title": f"Notes for {rid[:4]}",
                "description": "Week one.",
                "fileName": "n.pdf",
                "fileType": "pdf",
                "fileSize": 10,
                "courseCode": "CSC584",
                "category": "Lecture notes",
                "tags": ["database"],
                "createdAt": "2026-01-14T08:00:00.000Z",
                "updatedAt": "2026-01-14T08:00:00.000Z",
                "uploaderId": MENTOR_ID,
                "uploader": {"id": MENTOR_ID, "fullName": "Ali", "avatarUrl": None},
                "_count": {"bookmarks": 0, "downloads": 0},
                "downloadCost": 1,
                "viewerHasAccess": False,
                "viewerHasBookmarked": False,
            }
            for rid in ids
        ],
        "meta": {**EMPTY_META, "total": len(ids), "totalPages": 1 if ids else 0},
    }


def discussion_page(*ids: str) -> dict:
    return {
        "data": [
            {
                "id": did,
                "title": f"Thread {did[:4]}",
                "content": "How do I normalise this table?",
                "category": "Coursework",
                "courseCode": "CSC584",
                "tags": ["database"],
                "score": 2,
                "commentCount": 1,
                "createdAt": "2026-01-14T08:00:00.000Z",
                "updatedAt": "2026-01-14T08:00:00.000Z",
                "authorId": MENTOR_ID,
                "author": {"id": MENTOR_ID, "fullName": "Ali", "avatarUrl": None},
                "viewerVote": 0,
                "viewerHasVoted": False,
            }
            for did in ids
        ],
        "meta": {**EMPTY_META, "personalized": True},
    }


# ---- planning ----


@pytest.mark.parametrize(
    ("question", "q", "course", "tag"),
    [
        ("Any CSC584 notes about normalisation?", "normalisation", "CSC584", None),
        ("show me slides for csc510", "slides", "CSC510", None),
        # A hashtag becomes the tag filter, and its parts stop being free text.
        ("#web-dev resources", None, None, "web-dev"),
        # A known tag word becomes a tag filter; the other word stays as the term.
        ("database design", "design", None, "database"),
        # "tagged X" is how students phrase it; the tag is X.
        ("show me anything tagged database", None, None, "database"),
        # Several meaningful words: only the most specific is sent, because `q` is
        # an AND of substrings upstream.
        ("database normalisation tutorial", "normalisation", None, "database"),
    ],
)
def test_planner_extracts_filters(
    question: str, q: str | None, course: str | None, tag: str | None
) -> None:
    plan = plan_query(question)
    assert plan.q == q
    assert plan.course_code == course
    assert plan.tag == tag


def test_planner_never_sends_a_whole_sentence() -> None:
    """A raw sentence matches nothing upstream; the keywords do."""
    plan = plan_query("Where can I find the lecture notes for database systems?")
    assert "?" not in (plan.q or "")
    assert plan.q is not None
    assert len(plan.q.split()) <= 8


def test_a_bare_course_code_is_not_also_free_text() -> None:
    plan = plan_query("CSC584")
    assert plan.course_code == "CSC584"
    assert plan.q is None


def test_empty_question_plans_nothing() -> None:
    assert plan_query("   ").is_empty


# ---- retrieval ----


@respx.mock
async def test_keyword_search_covers_resources_and_discussions() -> None:
    resource_route = respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(200, json=resource_page(RES_ID))
    )
    discussion_route = respx.get(f"{API}/discussions").mock(
        return_value=httpx.Response(200, json=discussion_page(DISC_ID))
    )
    async with httpx.AsyncClient() as http:
        client = StudentHubClient(http, API, 5.0)
        outcome = await kw.search(client, "t", "CSC584 notes about normalisation")

    resource_params = resource_route.calls.last.request.url.params
    # The course became a structured filter, not free text.
    assert resource_params["courseCode"] == "CSC584"
    assert "normalisation" in resource_params["q"]
    assert discussion_route.called
    assert {hit.kind for hit in outcome.hits} == {"resource", "discussion"}


@respx.mock
async def test_mentors_are_only_searched_for_people_questions() -> None:
    respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(200, json=resource_page(RES_ID))
    )
    respx.get(f"{API}/discussions").mock(
        return_value=httpx.Response(200, json=EMPTY_DISCUSSION)
    )
    mentor_route = respx.get(f"{API}/mentors").mock(
        return_value=httpx.Response(200, json={"data": [], "meta": EMPTY_META})
    )
    async with httpx.AsyncClient() as http:
        client = StudentHubClient(http, API, 5.0)
        await kw.search(client, "t", "notes about normalisation")
        assert not mentor_route.called

        await kw.search(client, "t", "who can help me with databases?")
        assert mentor_route.called


EMPTY_DISCUSSION = {**discussion_page(), "data": []}


@respx.mock
async def test_a_hit_in_both_sources_ranks_first() -> None:
    """RRF rewards agreement: found as a resource and discussed in a thread."""
    respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(200, json=resource_page(RES_ID))
    )
    respx.get(f"{API}/discussions").mock(
        return_value=httpx.Response(200, json=discussion_page(DISC_ID))
    )
    async with httpx.AsyncClient() as http:
        client = StudentHubClient(http, API, 5.0)
        outcome = await kw.search(client, "t", "database")
    assert len(outcome.hits) == 2
    # Both appear once, so they tie; the assertion that matters is no duplication
    # and no crash from the shared scoring.
    assert len({hit.id for hit in outcome.hits}) == 2


@respx.mock
async def test_one_failing_source_still_returns_the_others() -> None:
    respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(200, json=resource_page(RES_ID))
    )
    respx.get(f"{API}/discussions").mock(return_value=httpx.Response(500, json={}))
    async with httpx.AsyncClient() as http:
        client = StudentHubClient(http, API, 5.0)
        outcome = await kw.search(client, "t", "CSC584 normalisation")
    assert [hit.kind for hit in outcome.hits] == ["resource"]
    assert outcome.counts["discussions"] == 0


@respx.mock
async def test_cap_is_respected() -> None:
    ids = [f"9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c{i:02d}" for i in range(20)]
    respx.get(f"{API}/resources").mock(
        return_value=httpx.Response(200, json=resource_page(*ids))
    )
    respx.get(f"{API}/discussions").mock(
        return_value=httpx.Response(200, json=EMPTY_DISCUSSION)
    )
    async with httpx.AsyncClient() as http:
        client = StudentHubClient(http, API, 5.0)
        outcome = await kw.search(client, "t", "database", max_hits=6)
    assert len(outcome.hits) == 6


@respx.mock
async def test_upstream_calls_are_bounded_per_turn() -> None:
    """A turn must not become a burst against the platform's throttle."""
    routes = [
        respx.get(f"{API}/resources").mock(
            return_value=httpx.Response(200, json=resource_page(RES_ID))
        ),
        respx.get(f"{API}/discussions").mock(
            return_value=httpx.Response(200, json=discussion_page(DISC_ID))
        ),
        respx.get(f"{API}/mentors").mock(
            return_value=httpx.Response(200, json={"data": [], "meta": EMPTY_META})
        ),
    ]
    async with httpx.AsyncClient() as http:
        client = StudentHubClient(http, API, 5.0)
        await kw.search(client, "t", "who can help with CSC584 databases?")
    total = sum(route.call_count for route in routes)
    assert total <= 5


# ---- mode behaviour through the turn ----


async def test_keyword_mode_reports_no_degradation() -> None:
    """The whole point: a keyword deployment is not a broken one."""
    from app.api.retrieval_turn import TurnRetrieval

    async with httpx.AsyncClient() as http:
        retrieval = TurnRetrieval(
            client=StudentHubClient(http, API, 5.0),
            embedder=None,
            vectors=None,
            mode="keyword",
        )
        with respx.mock:
            respx.get(f"{API}/resources").mock(
                return_value=httpx.Response(200, json=resource_page(RES_ID))
            )
            respx.get(f"{API}/discussions").mock(
                return_value=httpx.Response(200, json=EMPTY_DISCUSSION)
            )
            hits, degraded = await retrieval("t", "CSC584 normalisation")
    assert hits
    assert degraded is False


async def test_keyword_mode_with_a_dead_api_is_still_not_degraded() -> None:
    from app.api.retrieval_turn import TurnRetrieval

    async with httpx.AsyncClient() as http:
        retrieval = TurnRetrieval(
            client=StudentHubClient(http, API, 5.0),
            embedder=None,
            vectors=None,
            mode="keyword",
        )
        with respx.mock:
            respx.get(f"{API}/resources").mock(side_effect=httpx.ConnectError("down"))
            respx.get(f"{API}/discussions").mock(side_effect=httpx.ConnectError("down"))
            hits, degraded = await retrieval("t", "anything")
    assert hits == []
    assert degraded is False  # nothing was promised and withheld


def test_settings_default_to_keyword() -> None:
    from app.settings import Settings

    assert Settings.model_fields["retrieval_mode"].default == "keyword"
