"""Typed client behaviour: bearer forwarding, DTO parsing, error mapping."""

from __future__ import annotations

import httpx
import pytest
import respx

from app.clients.errors import (
    AuthExpired,
    NotFound,
    Throttled,
    ToolTimedOut,
    UpstreamError,
    ValidationFailed,
    error_from_status,
)
from app.clients.studenthub import (
    ResourceSort,
    StudentHubClient,
    normalize_tag,
)

BASE = "http://api.test"

ME_PAYLOAD = {
    "id": "3f1c2b4a-5d6e-4f70-8a9b-0c1d2e3f4a5b",
    "fullName": "Ali bin Ahmad",
    "studentId": "2023123456",
    "program": "Bachelor of Computer Science",
    "yearOfStudy": 2,
    "bio": None,
    "avatarUrl": None,
    "interest": ["#database", "#sql"],
    "createdAt": "2026-01-14T08:00:00.000Z",
    "email": "ali@student.uitm.edu.my",
    "role": "STUDENT",
    "isEmailVerified": True,
    "points": 5,
    "updatedAt": "2026-01-14T08:00:00.000Z",
}

RESOURCE = {
    "id": "9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d",
    "title": "CSC584 Lecture 1 Notes",
    "description": "Week one.",
    "fileName": "lecture-1.pdf",
    "fileType": "pdf",
    "fileSize": 204800,
    "courseCode": "CSC584",
    "category": "Lecture notes",
    "tags": ["database", "sql"],
    "createdAt": "2026-01-14T08:00:00.000Z",
    "updatedAt": "2026-01-14T08:00:00.000Z",
    "uploaderId": "3f1c2b4a-5d6e-4f70-8a9b-0c1d2e3f4a5b",
    "uploader": {
        "id": "3f1c2b4a-5d6e-4f70-8a9b-0c1d2e3f4a5b",
        "fullName": "Ali bin Ahmad",
        "avatarUrl": None,
    },
    "_count": {"bookmarks": 4, "downloads": 12},
    "downloadCost": 1,
    "viewerHasAccess": False,
    "viewerHasBookmarked": True,
    "fileKey": "must-not-leak",
    "fileUrl": "must-not-leak",
}

RESOURCE_LIST = {
    "data": [RESOURCE],
    "meta": {
        "page": 1,
        "limit": 20,
        "total": 1,
        "totalPages": 1,
        "personalized": False,
        "candidateWindow": 300,
        "truncated": False,
    },
}


@pytest.fixture
async def client() -> StudentHubClient:
    async with httpx.AsyncClient() as http:
        yield StudentHubClient(http, BASE, 10.0)  # type: ignore[misc]


@respx.mock
async def test_get_me_sends_bearer_and_parses_dto(client: StudentHubClient) -> None:
    route = respx.get(f"{BASE}/users/me").mock(
        return_value=httpx.Response(200, json=ME_PAYLOAD)
    )

    me = await client.get_me("caller-token")

    assert route.called
    request = route.calls.last.request
    assert request.headers["authorization"] == "Bearer caller-token"
    assert me.points == 5
    assert me.interest == ["#database", "#sql"]


@respx.mock
async def test_list_resources_builds_exact_query(client: StudentHubClient) -> None:
    route = respx.get(f"{BASE}/resources").mock(
        return_value=httpx.Response(200, json=RESOURCE_LIST)
    )

    result = await client.list_resources(
        "t", q="database", course_code="CSC584", tag="#Web Dev", limit=500, page=0
    )

    params = route.calls.last.request.url.params
    assert params["q"] == "database"
    assert params["courseCode"] == "CSC584"
    assert params["tag"] == "web-dev"
    assert params["sort"] == ResourceSort.RELEVANCE.value
    assert params["limit"] == "100"  # capped
    assert params["page"] == "1"
    assert "category" not in params
    assert result.meta.personalized is False


@respx.mock
async def test_resource_dto_never_exposes_file_keys(client: StudentHubClient) -> None:
    respx.get(f"{BASE}/resources/{RESOURCE['id']}").mock(
        return_value=httpx.Response(200, json=RESOURCE)
    )
    resource = await client.get_resource("t", str(RESOURCE["id"]))
    dumped = resource.model_dump()
    assert "fileKey" not in dumped
    assert "fileUrl" not in dumped
    # `_count` must be parsed, not silently dropped by pydantic.
    assert resource.counts.downloads == 12
    assert resource.counts.bookmarks == 4


@respx.mock
async def test_upstream_401_becomes_auth_expired(client: StudentHubClient) -> None:
    respx.get(f"{BASE}/users/me").mock(
        return_value=httpx.Response(
            401, json={"statusCode": 401, "message": "Unauthorized"}
        )
    )
    with pytest.raises(AuthExpired) as exc:
        await client.get_me("expired")
    assert exc.value.status == 401
    assert exc.value.info().code.value == "AUTH_EXPIRED"
    assert exc.value.info().userMessage == (
        "Your session has expired. Please sign in again."
    )


@respx.mock
async def test_upstream_429_becomes_throttled(client: StudentHubClient) -> None:
    respx.get(f"{BASE}/resources").mock(
        return_value=httpx.Response(
            429, json={"statusCode": 429, "message": "ThrottlerException"}
        )
    )
    with pytest.raises(Throttled):
        await client.list_resources("t")


@respx.mock
async def test_upstream_404_becomes_not_found(client: StudentHubClient) -> None:
    respx.get(f"{BASE}/resources/missing").mock(
        return_value=httpx.Response(
            404, json={"statusCode": 404, "message": "Resource not found"}
        )
    )
    with pytest.raises(NotFound):
        await client.get_resource("t", "missing")


@respx.mock
async def test_timeout_becomes_tool_timeout(client: StudentHubClient) -> None:
    respx.get(f"{BASE}/users/me").mock(side_effect=httpx.ConnectTimeout("slow"))
    with pytest.raises(ToolTimedOut):
        await client.get_me("t")


@respx.mock
async def test_validation_array_message_is_parsed(client: StudentHubClient) -> None:
    respx.get(f"{BASE}/resources").mock(
        return_value=httpx.Response(
            400,
            json={
                "statusCode": 400,
                "message": ["limit must not be greater than 100"],
                "error": "Bad Request",
            },
        )
    )
    with pytest.raises(ValidationFailed) as exc:
        await client.list_resources("t", limit=1000)
    assert exc.value.body is not None
    assert exc.value.body.message == ["limit must not be greater than 100"]


def test_error_mapping_table() -> None:
    cases = {
        401: AuthExpired,
        402: UpstreamError,
        403: UpstreamError,
        404: NotFound,
        409: ValidationFailed,
        429: Throttled,
        500: UpstreamError,
        503: UpstreamError,
    }
    for status, expected in cases.items():
        assert isinstance(error_from_status(status, {}), expected)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("#Web Dev", "web-dev"),
        ("webdev", "webdev"),
        ("  SQL_Server  ", "sql-server"),
        ("---", None),
        (None, None),
    ],
)
def test_normalize_tag(raw: str | None, expected: str | None) -> None:
    assert normalize_tag(raw) == expected


@respx.mock
async def test_get_resource_summary_hits_the_summary_route(
    client: StudentHubClient,
) -> None:
    """P2: ingest and `get_resource_text` both read this exact path."""
    route = respx.get(f"{BASE}/resources/{RESOURCE['id']}/summary").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": RESOURCE["id"],
                "title": RESOURCE["title"],
                "excerpt": "Normalisation removes redundancy.",
                "truncated": True,
            },
        )
    )
    summary = await client.get_resource_summary("caller-token", str(RESOURCE["id"]))

    assert route.called
    assert route.calls.last.request.headers["authorization"] == "Bearer caller-token"
    assert summary.excerpt == "Normalisation removes redundancy."
    assert summary.truncated is True


@respx.mock
async def test_summary_response_cannot_smuggle_file_keys(
    client: StudentHubClient,
) -> None:
    respx.get(f"{BASE}/resources/{RESOURCE['id']}/summary").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": RESOURCE["id"],
                "title": "T",
                "excerpt": "x",
                "truncated": False,
                "fileKey": "resources/2026/secret.pdf",
                "fileUrl": "https://storage.example/secret",
            },
        )
    )
    summary = await client.get_resource_summary("t", str(RESOURCE["id"]))
    dumped = summary.model_dump()
    assert "fileKey" not in dumped
    assert "fileUrl" not in dumped
