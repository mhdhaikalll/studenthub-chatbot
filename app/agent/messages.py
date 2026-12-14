"""Typed SSE events (spec §9.2). Names are frozen in `contracts.md`.

`done` is always the last event, and any `error` terminates the stream. The
serialiser in this module is the only thing that writes `text/event-stream`, so
the ordering rules live in exactly one place.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class EventName(str, Enum):
    RETRIEVING = "retrieving"
    TOOL_CALL = "tool_call"
    DELTA = "delta"
    CITATION = "citation"
    CONFIRM_REQUIRED = "confirm_required"
    ERROR = "error"
    DONE = "done"


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    ms: int = 0


class Citation(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["resource", "discussion", "mentor"]
    id: str
    title: str
    url: str
    courseCode: str | None = None


class _Event(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: EventName


class RetrievingEvent(_Event):
    name: Literal[EventName.RETRIEVING] = EventName.RETRIEVING
    query: str


class ToolCallEvent(_Event):
    name: Literal[EventName.TOOL_CALL] = EventName.TOOL_CALL
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    toolCallId: str | None = None


class DeltaEvent(_Event):
    name: Literal[EventName.DELTA] = EventName.DELTA
    text: str
    # True when this text replaces everything shown so far. Emitted when the model
    # spoke before calling a tool: that chatter is reasoning, not an answer, so the
    # client must not append the real answer onto it.
    replace: bool = False


class CitationEvent(_Event):
    name: Literal[EventName.CITATION] = EventName.CITATION
    kind: Literal["resource", "discussion", "mentor"]
    id: str
    title: str
    url: str
    courseCode: str | None = None


class ConfirmRequiredEvent(_Event):
    name: Literal[EventName.CONFIRM_REQUIRED] = EventName.CONFIRM_REQUIRED
    toolCallId: str
    tool: str
    args: dict[str, Any]
    humanSummary: str


class ErrorEvent(_Event):
    name: Literal[EventName.ERROR] = EventName.ERROR
    code: str
    userMessage: str


class DoneEvent(_Event):
    name: Literal[EventName.DONE] = EventName.DONE
    usage: Usage


SseEvent = Annotated[
    RetrievingEvent
    | ToolCallEvent
    | DeltaEvent
    | CitationEvent
    | ConfirmRequiredEvent
    | ErrorEvent
    | DoneEvent,
    Field(discriminator="name"),
]

_EVENT_ADAPTER: Final[TypeAdapter[SseEvent]] = TypeAdapter(SseEvent)


def encode(event: SseEvent) -> str:
    """One SSE frame. `done` and `error` are terminal by contract."""
    payload = _EVENT_ADAPTER.dump_json(event).decode()
    return f"event: {event.name.value}\ndata: {payload}\n\n"


def parse_event(raw: str) -> SseEvent:
    """Parse one frame. Used by tests and the reference client."""
    name: str | None = None
    data: str | None = None
    for line in raw.strip().splitlines():
        if line.startswith("event: "):
            name = line[len("event: ") :]
        elif line.startswith("data: "):
            data = line[len("data: ") :]
    if name is None or data is None:
        raise ValueError("malformed SSE frame")
    parsed: SseEvent = _EVENT_ADAPTER.validate_json(data)
    if parsed.name.value != name:
        raise ValueError(f"event name mismatch: {name} vs {parsed.name.value}")
    return parsed
