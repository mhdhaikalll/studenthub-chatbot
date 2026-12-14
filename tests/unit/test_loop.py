"""The agent loop: limits, write refusal, citation filtering, auth handling."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from app.agent.loop import AgentLoop, TurnLimits, TurnRequest
from app.agent.messages import (
    CitationEvent,
    ConfirmRequiredEvent,
    DeltaEvent,
    DoneEvent,
    ErrorEvent,
    RetrievingEvent,
    ToolCallEvent,
)
from app.agent.tools import Risk, Tool, ToolContext, ToolResult
from app.clients.errors import AuthExpired, ErrorCode, ErrorInfo
from app.llm.client import Completion, ToolCall


class FakeLLM:
    """Replays scripted turns; each entry is either text or a list of tool calls."""

    def __init__(self, script: list[Any], *, tokens: int = 10) -> None:
        self.script = list(script)
        self.tokens = tokens
        self.calls = 0
        self.seen_messages: list[list[dict[str, Any]]] = []

    def count_tokens(self, messages: list[dict[str, Any]]) -> int:
        return self.tokens

    async def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        timeout: float,  # noqa: ASYNC109 - mirrors the LLMClient interface
        max_tokens: int,
        model: str | None = None,
    ) -> AsyncIterator[str | Completion]:
        self.seen_messages.append(messages)
        step = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(step, list):
            yield Completion(tool_calls=step, input_tokens=5, output_tokens=1)
            return
        for chunk in ["Hel", "lo"]:
            yield chunk
        yield Completion(text=step, input_tokens=5, output_tokens=2)


def _ctx() -> ToolContext:
    return ToolContext(token="secret-token", client=None)  # type: ignore[arg-type]


async def _collect(loop: AgentLoop, request: TurnRequest) -> list[Any]:
    return [event async for event in loop.run(request, _ctx())]


def _call(name: str, args: dict[str, Any] | None = None) -> ToolCall:
    return ToolCall(tool_call_id=f"call-{name}", name=name, arguments=args or {})


def text_request() -> TurnRequest:
    return TurnRequest(user_text="hi", history=[])


async def test_plain_answer_streams_deltas_then_done() -> None:
    loop = AgentLoop(FakeLLM(["Hello!"]))
    events = await _collect(loop, text_request())
    assert isinstance(events[0], RetrievingEvent)
    assert any(isinstance(event, DeltaEvent) for event in events)
    assert isinstance(events[-1], DoneEvent)


async def test_first_event_is_retrieving() -> None:
    loop = AgentLoop(FakeLLM(["ok"]))
    events = await _collect(loop, text_request())
    assert isinstance(events[0], RetrievingEvent)
    assert events[0].query == "hi"


async def test_hop_limit_terminates_with_error() -> None:
    # Always asks for a tool: the loop must stop at MAX_HOPS, never spin.
    loop = AgentLoop(
        FakeLLM([[_call("search_resources", {"query": "x"})]]),
        limits=TurnLimits(max_hops=3, max_tool_calls=100),
    )

    async def fake_search(_ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
        return ToolResult(ok=True, data=[{"id": "r1"}], meta={"count": 1})

    loop._registry = {
        "search_resources": Tool(
            name="search_resources",
            risk=Risk.READ_PUBLIC,
            schema={"name": "search_resources", "parameters": {"properties": {}}},
            handler=fake_search,
            upstream="GET",
            path_template="/resources",
        )
    }
    events = await _collect(loop, text_request())
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].code == ErrorCode.BUDGET_EXCEEDED.value
    assert sum(isinstance(e, ToolCallEvent) for e in events) == 3


async def test_tool_call_cap_refuses_the_turn() -> None:
    calls = [_call("search_resources", {"query": str(i)}) for i in range(9)]
    loop = AgentLoop(
        FakeLLM([calls]),
        limits=TurnLimits(max_hops=5, max_tool_calls=8),
    )
    events = await _collect(loop, text_request())
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].code == ErrorCode.BUDGET_EXCEEDED.value


async def test_inline_write_is_never_executed() -> None:
    executed: list[str] = []

    async def write_handler(_ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
        executed.append("ran")
        return ToolResult(ok=True)

    write_tool = Tool(
        name="create_task",
        risk=Risk.WRITE,
        schema={"name": "create_task", "parameters": {"properties": {"title": {}}}},
        handler=write_handler,
        upstream="GET",
        path_template="/planner/tasks",
    )
    loop = AgentLoop(
        FakeLLM([[_call("create_task", {"title": "Do it"})]]),
        registry={"create_task": write_tool},
    )
    events = await _collect(loop, text_request())
    assert executed == []
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].code == ErrorCode.FORBIDDEN.value


async def test_write_proposer_receives_the_call_instead_of_executing() -> None:
    seen: list[ToolCall] = []

    async def propose(calls: list[ToolCall]) -> ConfirmRequiredEvent:
        seen.extend(calls)
        return ConfirmRequiredEvent(
            toolCallId="t1",
            tool="create_task",
            args={"title": "x"},
            humanSummary="Create x",
        )

    from app.agent.tools import REGISTRY

    registry = dict(REGISTRY)
    registry["create_task"] = Tool(
        name="create_task",
        risk=Risk.WRITE,
        schema={"name": "create_task", "parameters": {"properties": {"title": {}}}},
        handler=lambda *_: None,  # must never be called
        upstream="GET",
        path_template="/planner/tasks",
    )
    loop = AgentLoop(
        FakeLLM([[_call("create_task", {"title": "x"})]]),
        registry=registry,
        propose_write=propose,
    )
    events = await _collect(loop, text_request())
    assert isinstance(events[-1], ConfirmRequiredEvent)
    assert [c.name for c in seen] == ["create_task"]


async def test_citations_only_come_from_tool_results() -> None:
    from app.agent.messages import Citation

    async def search(_ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
        return ToolResult(
            ok=True,
            data=[{"id": "r1"}],
            citations=[
                Citation(kind="resource", id="r1", title="Real", url="/resources/r1")
            ],
        )

    from app.agent.tools import REGISTRY

    registry = dict(REGISTRY)
    registry["search_resources"] = Tool(
        name="search_resources",
        risk=Risk.READ_PUBLIC,
        schema=REGISTRY["search_resources"].schema,
        handler=search,
        upstream="GET",
        path_template="/resources",
    )
    loop = AgentLoop(
        FakeLLM([[_call("search_resources", {"query": "x"})], "See it."]),
        registry=registry,
    )
    events = await _collect(loop, text_request())
    citations = [e for e in events if isinstance(e, CitationEvent)]
    assert [c.id for c in citations] == ["r1"]
    assert isinstance(events[-1], DoneEvent)


async def test_duplicate_citations_are_emitted_once() -> None:
    from app.agent.messages import Citation
    from app.agent.tools import REGISTRY

    async def search(_ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
        return ToolResult(
            ok=True,
            citations=[
                Citation(kind="resource", id="r1", title="Real", url="/resources/r1")
            ],
        )

    registry = dict(REGISTRY)
    registry["search_resources"] = Tool(
        name="search_resources",
        risk=Risk.READ_PUBLIC,
        schema=REGISTRY["search_resources"].schema,
        handler=search,
        upstream="GET",
        path_template="/resources",
    )
    loop = AgentLoop(
        FakeLLM(
            [
                [_call("search_resources", {"query": "a"})],
                [_call("search_resources", {"query": "b"})],
                "done",
            ]
        ),
        registry=registry,
    )
    events = await _collect(loop, text_request())
    assert sum(isinstance(e, CitationEvent) for e in events) == 1


async def test_auth_expired_ends_the_turn() -> None:
    from app.agent.tools import REGISTRY

    async def search(_ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
        raise AuthExpired(401)

    registry = dict(REGISTRY)
    registry["search_resources"] = Tool(
        name="search_resources",
        risk=Risk.READ_PUBLIC,
        schema=REGISTRY["search_resources"].schema,
        handler=search,
        upstream="GET",
        path_template="/resources",
    )
    loop = AgentLoop(
        FakeLLM([[_call("search_resources", {"query": "x"})], "should not happen"]),
        registry=registry,
    )
    events = await _collect(loop, text_request())
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].code == "AUTH_EXPIRED"


async def test_unknown_tool_name_is_not_executed() -> None:
    loop = AgentLoop(FakeLLM([[_call("admin_delete_everything")], "ok"]))
    events = await _collect(loop, text_request())
    tool_events = [e for e in events if isinstance(e, ToolCallEvent)]
    assert [e.tool for e in tool_events] == ["admin_delete_everything"]
    assert isinstance(events[-1], DoneEvent)


async def test_input_token_cap_rejects_the_turn() -> None:
    loop = AgentLoop(FakeLLM(["ok"], tokens=20_000))
    events = await _collect(loop, text_request())
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].code == ErrorCode.BUDGET_EXCEEDED.value


async def test_tool_arguments_never_include_a_token() -> None:
    from app.agent.tools import REGISTRY

    async def search(_ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
        return ToolResult(ok=True)

    registry = dict(REGISTRY)
    registry["search_resources"] = Tool(
        name="search_resources",
        risk=Risk.READ_PUBLIC,
        schema={"name": "search_resources", "parameters": {"properties": {}}},
        handler=search,
        upstream="GET",
        path_template="/resources",
    )
    loop = AgentLoop(
        FakeLLM([[_call("search_resources", {"query": "x", "token": "leak"})], "ok"]),
        registry=registry,
    )
    events = await _collect(loop, text_request())
    tool_event = next(e for e in events if isinstance(e, ToolCallEvent))
    assert "token" not in tool_event.args


async def test_cancel_event_stops_the_turn() -> None:
    import asyncio

    loop = AgentLoop(FakeLLM([[_call("search_resources", {"query": "x"})], "ok"]))
    event = asyncio.Event()
    event.set()
    events = [e async for e in loop.run(text_request(), _ctx(), cancel=event)]
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].code == ErrorCode.VALIDATION.value


async def test_wall_clock_timeout_terminates() -> None:
    class SlowLLM(FakeLLM):
        async def stream(
            self, *args: Any, **kwargs: Any
        ) -> AsyncIterator[str | Completion]:
            import asyncio

            await asyncio.sleep(5)
            yield Completion(text="late")

    loop = AgentLoop(SlowLLM([]), limits=TurnLimits(wall_clock_seconds=0.05))
    events = await _collect(loop, text_request())
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].code == ErrorCode.TOOL_TIMEOUT.value


def test_forbidden_flag_tool_is_representable() -> None:
    """The refusal branch must be reachable even though P1 has no write tools."""
    assert (
        ErrorInfo(code=ErrorCode.FORBIDDEN, userMessage="x").code is ErrorCode.FORBIDDEN
    )


async def test_pre_tool_chatter_is_replaced_not_appended() -> None:
    """The model often says "I'll search..." before calling a tool.

    That is reasoning, not an answer: the stream must tell the client to clear it,
    so the final answer does not read "I'll search for CSC584.Here are ...".
    """
    from app.agent.messages import DeltaEvent
    from app.agent.tools import REGISTRY

    async def search(_ctx: Any, _args: dict[str, Any]) -> Any:
        from app.agent.base import ToolResult

        return ToolResult(ok=True, data=[{"id": "r1"}])

    registry = dict(REGISTRY)
    registry["search_resources"] = Tool(
        name="search_resources",
        risk=Risk.READ_PUBLIC,
        schema=REGISTRY["search_resources"].schema,
        handler=search,
        upstream="GET",
        path_template="/resources",
    )

    class ChattyLLM(FakeLLM):
        async def stream(self, messages: Any, **kwargs: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                for part in ["I'll search ", "for that."]:
                    yield part
                yield Completion(
                    text="I'll search for that.",
                    tool_calls=[_call("search_resources", {"query": "x"})],
                )
                return
            yield "Here are"
            yield " the results."
            yield Completion(text="Here are the results.")

    events = await _collect(AgentLoop(ChattyLLM([]), registry=registry), text_request())
    deltas = [e for e in events if isinstance(e, DeltaEvent)]
    assert deltas[0].replace is False  # the chatter streams normally first
    clears = [d for d in deltas if d.replace]
    assert len(clears) == 1  # exactly one instruction to clear
    final = "".join(d.text for d in deltas[deltas.index(clears[0]) :])
    assert final == "Here are the results."
    assert "I'll search" not in final
