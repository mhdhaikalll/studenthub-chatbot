"""P4 unit: write summaries, the atomic approval claim, and the executor."""

from __future__ import annotations

import time
from typing import Any

import httpx
import pytest
import respx

from app.agent.confirm import PendingMismatch, PendingNotFound, PendingStore
from app.agent.execute import execute_approved
from app.agent.writes import InvalidWrite, summarize
from app.clients.writes import WriteClient

API = "http://api.test"
RID = "9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d"
DID = "1b2c3d4e-5f60-4a7b-8c9d-0e1f2a3b4c5d"

# ---- summaries: the sentence a human approves ----


def test_create_task_summary_states_title_date_and_priority() -> None:
    validated = summarize(
        "create_task",
        {"title": "  Finish CSC584 lab ", "dueDate": "2026-11-26", "priority": "HIGH"},
    )
    assert (
        validated.human_summary
        == 'Create the task "Finish CSC584 lab" due 2026-11-26, high priority?'
    )
    assert validated.args["title"] == "Finish CSC584 lab"


def test_create_task_summary_omits_absent_date_and_priority() -> None:
    validated = summarize("create_task", {"title": "Buy coffee"})
    assert validated.human_summary == 'Create the task "Buy coffee"?'
    # Only the fields the user asked for: approval shows exactly what will run.
    assert validated.args == {"title": "Buy coffee"}


@pytest.mark.parametrize(
    "args",
    [
        {"title": "   "},
        {"title": "x", "dueDate": "26/11/2026"},
        {"title": "x", "dueDate": "2026-02-31"},
        {"title": "x", "priority": "URGENT"},
    ],
)
def test_create_task_rejects_bad_input(args: dict[str, Any]) -> None:
    with pytest.raises(InvalidWrite):
        summarize("create_task", args)


def test_bookmark_summary_says_it_does_not_download() -> None:
    validated = summarize(
        "bookmark_resource", {"resourceId": RID, "title": "Lecture 1"}
    )
    assert "does not download" in validated.human_summary
    assert validated.args == {"resourceId": RID}


def test_bookmark_requires_a_uuid() -> None:
    with pytest.raises(InvalidWrite):
        summarize("bookmark_resource", {"resourceId": "lecture-1"})


def test_comment_summary_truncates_but_stores_everything() -> None:
    long = "a" * 600
    validated = summarize("post_comment", {"discussionId": DID, "content": long})
    assert "..." in validated.human_summary
    assert validated.args["content"] == long


def test_comment_rejects_empty_content() -> None:
    with pytest.raises(InvalidWrite):
        summarize("post_comment", {"discussionId": DID, "content": "a"})


def test_unknown_tool_is_not_a_write() -> None:
    with pytest.raises(InvalidWrite):
        summarize("delete_task", {"id": RID})


# ---- pending store: exactly-once approval ----


class FakeRedis:
    """Redis semantics the chatbot relies on: atomic GETDEL, SCAN with a glob.

    `getdel` is what makes a double-approve a 409; implementing it as a plain
    pop is exactly the atomic behaviour the real command guarantees.
    """

    def __init__(self) -> None:
        self.store: dict[str, Any] = {}
        self.expiry: dict[str, int] = {}

    async def aclose(self) -> None:
        return None

    async def set(
        self,
        key: str,
        value: Any,
        *,
        ex: int | None = None,
        px: int | None = None,
        nx: bool = False,
    ) -> bool | None:
        if nx and key in self.store:
            return None
        self.store[key] = value
        if ex:
            self.expiry[key] = ex
        if px:
            self.expiry[key] = px
        return True

    async def get(self, key: str) -> Any:
        return self.store.get(key)

    async def getdel(self, key: str) -> Any:
        self.expiry.pop(key, None)
        return self.store.pop(key, None)

    async def delete(self, key: str) -> int:
        self.expiry.pop(key, None)
        return 1 if self.store.pop(key, None) is not None else 0

    async def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> Any:
        # redis-py signature: eval(script, numkeys, *keys_and_args). Covers the
        # budget counters, the turn lock, and the old-Redis claim script.
        key = str(keys_and_args[0])
        if "INCR" in script:
            current = int(self.store.get(key, 0)) + 1
            self.store[key] = current
            return current
        if "get" in script:
            if self.store.get(key) == str(keys_and_args[1]):
                self.store.pop(key, None)
                return 1
            return 0
        raise AssertionError("unexpected script")

    async def scan_iter(self, match: str, count: int = 10) -> Any:
        import fnmatch

        for key in list(self.store):
            if fnmatch.fnmatchcase(key, match):
                yield key


async def test_approval_claims_exactly_once() -> None:
    store = PendingStore(FakeRedis())  # type: ignore[arg-type]
    pending = await store.put(
        session_id="s1",
        user_hash="h1",
        tool="create_task",
        args={"title": "x"},
        human_summary='Create the task "x"?',
    )
    first = await store.claim(
        session_id="s1", tool_call_id=pending.tool_call_id, user_hash="h1"
    )
    assert first.tool == "create_task"
    with pytest.raises(PendingNotFound):
        # Double approve: the pending was consumed by the first claim.
        await store.claim(
            session_id="s1", tool_call_id=pending.tool_call_id, user_hash="h1"
        )


async def test_expired_pending_is_not_found() -> None:
    from app.agent import confirm

    store = PendingStore(FakeRedis())  # type: ignore[arg-type]
    original = confirm.PENDING_TTL_SECONDS
    pending = await store.put(
        session_id="s1",
        user_hash="h1",
        tool="create_task",
        args={"title": "x"},
        human_summary="Create?",
    )
    # Age the record past the TTL.
    stale = PendingStore(FakeRedis())  # type: ignore[arg-type]
    stale._redis.store = store._redis.store  # type: ignore[attr-defined]
    key = next(iter(store._redis.store))  # type: ignore[attr-defined]
    store._redis.store[key] = store._redis.store[key].replace(  # type: ignore[attr-defined]
        f'"createdAt": {pending.created_at}',
        f'"createdAt": {time.time() - original - 10}',
    )
    with pytest.raises(PendingNotFound):
        await stale.claim(
            session_id="s1", tool_call_id=pending.tool_call_id, user_hash="h1"
        )


async def test_another_users_approval_is_refused_and_kept() -> None:
    redis = FakeRedis()
    store = PendingStore(redis)  # type: ignore[arg-type]
    pending = await store.put(
        session_id="s1",
        user_hash="owner",
        tool="create_task",
        args={"title": "x"},
        human_summary="Create?",
    )
    with pytest.raises(PendingMismatch):
        await store.claim(
            session_id="s1", tool_call_id=pending.tool_call_id, user_hash="intruder"
        )
    # The owner can still approve it: a stranger cannot consume it as a side effect.
    claimed = await store.claim(
        session_id="s1", tool_call_id=pending.tool_call_id, user_hash="owner"
    )
    assert claimed.tool_call_id == pending.tool_call_id


async def test_a_new_proposal_replaces_the_previous_one() -> None:
    redis = FakeRedis()
    store = PendingStore(redis)  # type: ignore[arg-type]
    first = await store.put(
        session_id="s1",
        user_hash="h",
        tool="create_task",
        args={"title": "one"},
        human_summary="one?",
    )
    second = await store.put(
        session_id="s1",
        user_hash="h",
        tool="create_task",
        args={"title": "two"},
        human_summary="two?",
    )
    with pytest.raises(PendingNotFound):
        await store.claim(
            session_id="s1", tool_call_id=first.tool_call_id, user_hash="h"
        )
    claimed = await store.claim(
        session_id="s1", tool_call_id=second.tool_call_id, user_hash="h"
    )
    assert claimed.args["title"] == "two"


# ---- executor ----


@respx.mock
async def test_create_task_executes_the_approved_call() -> None:
    route = respx.post(f"{API}/planner/tasks").mock(
        return_value=httpx.Response(
            201,
            json={
                "id": "t1",
                "sourceType": "TASK",
                "title": "Finish CSC584 lab",
                "description": None,
                "dueDate": "2026-11-26",
                "priority": "HIGH",
                "status": "TODO",
                "completedAt": None,
                "daysUntilDue": 3,
                "isOverdue": False,
                "editable": True,
                "link": None,
            },
        )
    )
    async with httpx.AsyncClient() as http:
        result = await execute_approved(
            WriteClient(http, API, 5.0),
            "caller-jwt",
            "create_task",
            {"title": "Finish CSC584 lab", "dueDate": "2026-11-26", "priority": "HIGH"},
        )
    assert result.ok
    assert result.meta["kind"] == "task"
    assert route.calls.last.request.headers["authorization"] == "Bearer caller-jwt"


@respx.mock
async def test_bookmark_executes_and_reports_created() -> None:
    route = respx.post(f"{API}/resources/{RID}/bookmark").mock(
        return_value=httpx.Response(204)
    )
    async with httpx.AsyncClient() as http:
        result = await execute_approved(
            WriteClient(http, API, 5.0), "t", "bookmark_resource", {"resourceId": RID}
        )
    assert result.ok and route.called
    assert result.data[0]["viewerHasBookmarked"] is True


@respx.mock
async def test_comment_executes_with_the_approved_text() -> None:
    route = respx.post(f"{API}/discussions/{DID}/comments").mock(
        return_value=httpx.Response(
            201,
            json={
                "id": "c1",
                "content": "Try the ERD first.",
                "createdAt": "2026-11-20T08:00:00.000Z",
                "updatedAt": "2026-11-20T08:00:00.000Z",
                "authorId": "u1",
                "author": {"id": "u1", "fullName": "Aiman", "avatarUrl": None},
            },
        )
    )
    async with httpx.AsyncClient() as http:
        result = await execute_approved(
            WriteClient(http, API, 5.0),
            "t",
            "post_comment",
            {"discussionId": DID, "content": "Try the ERD first."},
        )
    import json

    sent = json.loads(route.calls.last.request.content)
    assert sent == {"content": "Try the ERD first."}
    assert result.ok


@respx.mock
async def test_upstream_rejection_is_reported_not_retried() -> None:
    route = respx.post(f"{API}/planner/tasks").mock(
        return_value=httpx.Response(
            400, json={"statusCode": 400, "message": ["title must be shorter"]}
        )
    )
    async with httpx.AsyncClient() as http:
        result = await execute_approved(
            WriteClient(http, API, 5.0), "t", "create_task", {"title": "x"}
        )
    assert not result.ok
    assert result.error is not None and result.error.code.value == "VALIDATION"
    assert route.call_count == 1


async def test_invalid_stored_args_never_reach_the_api() -> None:
    async with httpx.AsyncClient() as http:
        result = await execute_approved(
            WriteClient(http, API, 5.0), "t", "create_task", {"title": ""}
        )
    assert not result.ok
