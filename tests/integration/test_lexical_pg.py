"""Content index on a real PostgreSQL: ingest, search, idempotency, prune.

Needs migration 003 applied at `TEST_VECTOR_URL` (the compose file applies every
file in `migrations/` on first boot). No pgvector features or embedder are used.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx
from psycopg import connect

from app.clients.studenthub import StudentHubClient
from app.ingest.lexical import LexicalIngestor
from app.llm.client import Completion
from app.retrieval.lexical import LexicalStore

DSN = os.environ.get(
    "TEST_VECTOR_URL", "postgresql://chatbot:chatbot@localhost:5544/chatbot_vectors"
)
API = "http://api.test"


def _ready() -> bool:
    try:
        with connect(DSN, connect_timeout=3) as conn, conn.cursor() as cur:
            cur.execute("SELECT 1 FROM resource_text LIMIT 1")
        return True
    except Exception:
        return False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _ready(), reason="no resource_text table at TEST_VECTOR_URL"
    ),
]

TEXT = (
    "Serializable isolation prevents phantom reads by locking key ranges. "
    "Snapshot isolation allows write skew anomalies under concurrent updates."
)


@pytest.fixture(autouse=True)
def _clean() -> None:
    with connect(DSN, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM resource_text")


def _listing(*items: dict[str, Any]) -> dict[str, Any]:
    meta = {
        "page": 1,
        "limit": 100,
        "total": len(items),
        "totalPages": 1,
        "personalized": False,
        "candidateWindow": 0,
        "truncated": False,
    }
    base = {
        "fileName": "n.pdf",
        "fileType": "pdf",
        "fileSize": 1,
        "category": "Lecture notes",
        "tags": ["databases"],
        "createdAt": "2026-01-14T08:00:00.000Z",
        "updatedAt": "2026-01-14T08:00:00.000Z",
        "uploaderId": str(uuid.uuid4()),
        "uploader": {"id": str(uuid.uuid4()), "fullName": "Ali", "avatarUrl": None},
        "_count": {"bookmarks": 0, "downloads": 0},
        "downloadCost": 1,
        "viewerHasAccess": False,
        "viewerHasBookmarked": False,
        "description": None,
    }
    return {"data": [{**base, **item} for item in items], "meta": meta}


class CountingLLM:
    def __init__(self, reply: str) -> None:
        self.reply, self.calls = reply, 0

    async def stream(self, *_: Any, **__: Any) -> AsyncIterator[str | Completion]:
        self.calls += 1
        yield self.reply
        yield Completion(text=self.reply)

    def count_tokens(self, _: list[dict[str, Any]]) -> int:
        return 0


def _mount(
    router: respx.MockRouter, files: dict[str, tuple[str, str, str | None]]
) -> None:
    """files: id -> (title, excerpt, courseCode)."""
    router.get(f"{API}/resources").respond(
        200,
        json=_listing(
            *({"id": i, "title": t, "courseCode": c} for i, (t, _, c) in files.items())
        ),
    )
    for rid, (title, excerpt, _) in files.items():
        router.get(f"{API}/resources/{rid}/summary").respond(
            200,
            json={"id": rid, "title": title, "excerpt": excerpt, "truncated": True},
        )


async def _ingest(files: dict[str, Any], llm: Any = None, *, force: bool = False):
    store = LexicalStore(DSN)
    with respx.mock(assert_all_called=False) as router:
        _mount(router, files)
        async with httpx.AsyncClient() as http:
            ingestor = LexicalIngestor(
                client=StudentHubClient(http, API, 5),
                token="tok",
                store=store,
                llm=llm,
            )
            return store, await ingestor.run(force=force)


async def test_finds_a_file_by_words_that_are_only_in_its_text() -> None:
    rid = str(uuid.uuid4())
    store, report = await _ingest({rid: ("Week 7 slides", TEXT, "CSC584")})
    assert report.indexed == 1

    # "phantom" appears in neither the title nor any metadata.
    hits = await store.search("what does it say about phantom reads?")
    assert [h.resource_id for h in hits] == [rid]
    assert "phantom" in hits[0].snippet
    assert hits[0].truncated is True
    assert await store.search("quantum chromodynamics") == []


async def test_course_filter_and_empty_question() -> None:
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    store, _ = await _ingest({a: ("A", TEXT, "CSC584"), b: ("B", TEXT, "ISP610")})
    hits = await store.search("snapshot isolation", course_code="ISP610")
    assert [h.resource_id for h in hits] == [b]
    assert await store.search("   ") == []
    # Hostile input is a parameter, never SQL.
    assert await store.search("'; DROP TABLE resource_text; --") == []
    assert await store.count() == 2


async def test_rerun_is_idempotent_and_prunes_deleted_files() -> None:
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    files = {a: ("A", TEXT, None), b: ("B", "Normalisation removes redundancy.", None)}
    store, first = await _ingest(files)
    assert (first.indexed, first.skipped) == (2, 0)

    _, second = await _ingest(files)
    assert (second.indexed, second.skipped) == (0, 2)

    _, forced = await _ingest(files, force=True)
    assert forced.indexed == 2

    # `b` is gone from the platform: it must stop being served.
    await _ingest({a: files[a]})
    assert await store.count() == 1
    assert await store.search("normalisation redundancy") == []


async def test_changed_text_or_title_is_reindexed() -> None:
    rid = str(uuid.uuid4())
    store, _ = await _ingest({rid: ("Old title", TEXT, None)})
    _, again = await _ingest({rid: ("New title", TEXT, None)})
    assert again.indexed == 1
    assert (await store.search("zebra")) == []
    assert (await store.search("new title"))[0].title == "New title"


async def test_empty_excerpt_is_recorded_as_nothing_to_find() -> None:
    rid = str(uuid.uuid4())
    store, report = await _ingest({rid: ("Scanned", "   ", None)})
    assert report.empty == 1 and await store.count() == 0


async def test_summary_is_searchable_and_attempted_once() -> None:
    rid = str(uuid.uuid4())
    reply = json.dumps(
        {
            "keyConcepts": ["write skew"],
            "examTopics": ["concurrency anomalies"],
            "prerequisites": [],
            "estimatedStudyMinutes": 30,
        }
    )
    llm = CountingLLM(reply)
    store, report = await _ingest({rid: ("Slides", TEXT, None)}, llm)
    assert report.indexed == 1 and llm.calls == 1

    # "anomalies" is in the excerpt too; "concurrency" only in the summary's topic.
    hits = await store.search("concurrency anomalies")
    assert hits and "Exam topics: concurrency anomalies" in hits[0].summary_text

    await _ingest({rid: ("Slides", TEXT, None)}, llm)
    assert llm.calls == 1  # unchanged file: no second LLM call


async def test_failed_summary_still_indexes_and_is_not_retried_every_pass() -> None:
    rid = str(uuid.uuid4())
    llm = CountingLLM("this is not json")
    store, report = await _ingest({rid: ("Slides", TEXT, None)}, llm)
    assert report.indexed == 1 and report.failed == 0
    assert await store.search("phantom reads")  # content search unaffected
    await _ingest({rid: ("Slides", TEXT, None)}, llm)
    assert llm.calls == 1


async def test_turning_summaries_on_later_backfills_only_missing_ones() -> None:
    rid = str(uuid.uuid4())
    await _ingest({rid: ("Slides", TEXT, None)})  # indexed without a summary
    llm = CountingLLM(
        json.dumps(
            {
                "keyConcepts": ["isolation"],
                "examTopics": [],
                "prerequisites": [],
                "estimatedStudyMinutes": 5,
            }
        )
    )
    _, report = await _ingest({rid: ("Slides", TEXT, None)}, llm)
    assert report.indexed == 1 and llm.calls == 1


async def test_ping_reports_a_missing_table_as_a_failure() -> None:
    await LexicalStore(DSN).ping()
    with pytest.raises(Exception):  # noqa: B017 - any connection/relation error
        await LexicalStore("postgresql://x:y@127.0.0.1:1/none").ping()
