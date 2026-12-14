"""SSE event models: ordering, framing and the terminal-event rule."""

from __future__ import annotations

import json

import pytest

from app.agent.messages import (
    CitationEvent,
    DeltaEvent,
    DoneEvent,
    ErrorEvent,
    EventName,
    RetrievingEvent,
    Usage,
    encode,
    parse_event,
)

FROZEN_EVENTS = [
    "retrieving",
    "tool_call",
    "delta",
    "citation",
    "confirm_required",
    "error",
    "done",
]


def test_event_names_are_frozen() -> None:
    assert [event.value for event in EventName] == FROZEN_EVENTS
    assert EventName.DONE.value == "done"


def test_encode_produces_a_single_sse_frame() -> None:
    frame = encode(DeltaEvent(text="hello"))
    assert frame.startswith("event: delta\n")
    assert frame.endswith("\n\n")
    assert frame.count("\n\n") == 1


def test_round_trip_delta() -> None:
    event = parse_event(encode(DeltaEvent(text='hello"world"')))
    assert isinstance(event, DeltaEvent)
    assert event.text == 'hello"world"'


def test_round_trip_done_carries_usage() -> None:
    event = parse_event(
        encode(
            DoneEvent(
                usage=Usage(input_tokens=10, output_tokens=4, tool_calls=2, ms=900)
            )
        )
    )
    assert isinstance(event, DoneEvent)
    assert event.usage.tool_calls == 2


def test_round_trip_citation_uses_contract_field_names() -> None:
    event = encode(
        CitationEvent(
            kind="resource",
            id="abc",
            title="Lecture 1",
            url="/resources/abc",
            courseCode="CSC584",
        )
    )
    payload = json.loads(event.split("data: ", 1)[1])
    assert payload["courseCode"] == "CSC584"
    assert "course_code" not in payload


def test_parse_rejects_unknown_event_name() -> None:
    with pytest.raises(ValueError):
        parse_event('event: teleport\ndata: {"name": "teleport"}\n\n')


def test_parse_rejects_malformed_frame() -> None:
    with pytest.raises(ValueError):
        parse_event("event: done")


def test_error_event_is_small_and_typed() -> None:
    event = ErrorEvent(code="AUTH_EXPIRED", userMessage="Please sign in again.")
    frame = encode(event)
    assert json.loads(frame.split("data: ", 1)[1])["code"] == "AUTH_EXPIRED"
    assert "traceback" not in frame.lower()


def test_retrieving_event_carries_only_the_query() -> None:
    event = RetrievingEvent(query="notes for CSC584")
    frame = encode(event)
    assert "notes for CSC584" in frame
    assert "token" not in frame.lower()
