"""The agent loop (spec §8.1) with the hard limits from §8.2.

Invariants enforced here, not in the prompt:
- a WRITE never executes inline; the turn stops with `confirm_required` (P4) or a
  refusal (P1, where no write tool exists),
- citations are only the ones a tool returned this turn,
- a `401` from upstream ends the turn with `AUTH_EXPIRED`,
- hop, tool-call, token and wall-clock caps all terminate the turn,
- the stream always ends with exactly one terminal event (`done` or `error`).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.agent import citations
from app.agent import prompt as prompt_mod
from app.agent.messages import (
    Citation,
    CitationEvent,
    ConfirmRequiredEvent,
    DeltaEvent,
    DoneEvent,
    ErrorEvent,
    RetrievingEvent,
    SseEvent,
    ToolCallEvent,
    Usage,
)
from app.agent.tools import (
    REGISTRY,
    Risk,
    Tool,
    ToolContext,
    ToolResult,
    error_result,
)
from app.clients.errors import AuthExpired, ErrorCode, ErrorInfo, UpstreamError
from app.guard import injection
from app.llm.client import Completion, LLMClient, LLMError, ToolCall
from app.obs import metrics
from app.obs.logging import LOGGER
from app.obs.tracing import span as tracing_span

RetrieveFn = Callable[[str], Awaitable[list[dict[str, Any]]]]
# Returns (hits, vector_degraded): a degraded search must be stated, never hidden.
RetrieveHitsFn = Callable[[str], Awaitable[tuple[list[dict[str, Any]], bool]]]
WriteProposer = Callable[[list[ToolCall]], Awaitable[ConfirmRequiredEvent | None]]


class TurnRejected(Exception):
    """A limit was hit; `event` is the terminal SSE event to emit."""

    def __init__(self, event: ErrorEvent) -> None:
        self.event = event
        super().__init__(event.code)


@dataclass
class TurnLimits:
    max_hops: int = 5
    max_tool_calls: int = 8
    max_input_tokens: int = 12_000
    max_output_tokens: int = 1000
    # Hosted models on a shared endpoint routinely take 10-20 s per call, and a
    # turn may make several. A 30 s wall clock turned healthy slow turns into
    # timeouts; 60 s is still a hard ceiling on a runaway turn.
    wall_clock_seconds: float = 60.0
    llm_timeout_seconds: float = 30.0


@dataclass
class TurnState:
    turn_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    started: float = field(default_factory=time.monotonic)
    citations: list[Citation] = field(default_factory=list)
    seen_citation_ids: set[str] = field(default_factory=set)
    # Everything the model was actually shown, for the citation audit: tool payload
    # ids and course codes are grounding even when they are not citations.
    grounded_ids: set[str] = field(default_factory=set)
    grounded_courses: set[str] = field(default_factory=set)
    streamed_text: bool = False
    pre_tool_chatter: bool = False
    # Only the final answer, not pre-tool reasoning: this is what gets audited.
    streamed_answer: str = ""

    def usage(self) -> Usage:
        return Usage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            tool_calls=self.tool_calls,
            ms=int((time.monotonic() - self.started) * 1000),
        )


@dataclass
class TurnRequest:
    user_text: str
    history: list[dict[str, Any]]
    caller_facts: dict[str, Any] | None = None
    retrieve: RetrieveHitsFn | None = None
    # True when a failed retrieval means a partial search the model must disclose.
    # In keyword mode a retrieval failure is an empty result, not a fault.
    degraded_on_failure: bool = True


def _error(code: ErrorCode, message: str) -> ErrorEvent:
    return ErrorEvent(code=code.value, userMessage=message)


class AgentLoop:
    def __init__(
        self,
        llm: LLMClient,
        *,
        limits: TurnLimits | None = None,
        registry: dict[str, Tool] | None = None,
        propose_write: WriteProposer | None = None,
        log_prompts: bool = False,
    ) -> None:
        self._llm = llm
        self._limits = limits or TurnLimits()
        self._registry = registry if registry is not None else REGISTRY
        # P4 replaces the refusal with a confirmation; default stays a refusal so a
        # misconfigured deployment can never execute a write.
        self._propose_write = propose_write
        # LOG_PROMPTS: off by default because prompts carry student text. When on,
        # the message list is logged at DEBUG, still passed through redaction (which
        # strips tokens, cookies and emails) and truncated.
        self._log_prompts = log_prompts

    async def run(
        self,
        request: TurnRequest,
        tool_ctx: ToolContext,
        *,
        cancel: asyncio.Event | None = None,
    ) -> AsyncIterator[SseEvent]:
        """Public entry point: guarantees a single terminal event."""
        state = TurnState()
        terminated = False
        try:
            async with asyncio.timeout(self._limits.wall_clock_seconds):
                async for event in self._run_inner(request, tool_ctx, state, cancel):
                    terminated = terminated or isinstance(event, DoneEvent | ErrorEvent)
                    yield event
        except TimeoutError:
            if terminated:
                return
            yield _error(
                ErrorCode.TOOL_TIMEOUT,
                "That took too long to answer. Try a narrower question.",
            )
        except TurnRejected as rejected:
            if terminated:
                return
            yield rejected.event
        except LLMError:
            if terminated:
                return
            yield _error(
                ErrorCode.UPSTREAM_UNAVAILABLE,
                "The assistant is unavailable right now. Please try again.",
            )
        except Exception:
            if terminated:
                return
            # Never echo provider or upstream detail to the caller.
            yield _error(
                ErrorCode.UPSTREAM_UNAVAILABLE,
                "Something went wrong answering that. Please try again.",
            )

    async def _run_inner(
        self,
        request: TurnRequest,
        tool_ctx: ToolContext,
        state: TurnState,
        cancel: asyncio.Event | None,
    ) -> AsyncIterator[SseEvent]:
        yield RetrievingEvent(query=request.user_text)

        hits: list[dict[str, Any]] = []
        degraded = False
        if request.retrieve is not None:
            try:
                with tracing_span("retrieval", query_chars=len(request.user_text)):
                    hits, degraded = await request.retrieve(request.user_text)
            except Exception:
                # Retrieval is never fatal. Whether that counts as degraded depends
                # on the mode: hybrid means the search was partial, keyword means
                # there simply was nothing to find.
                hits, degraded = [], request.degraded_on_failure
        if degraded:
            LOGGER.info("retrieval_degraded", reason="metadata_only")

        # Retrieved hits are put in front of the model, so they are grounding: an
        # answer that links one of them is quoted, not invented. Without this the
        # audit withheld answers the model had been explicitly given the source for.
        for hit in hits:
            _harvest(hit, state)

        # Screen what came back before it is framed for the model: a detection is
        # counted and logged (text never is), and candidate injection is the signal
        # the dashboards in spec 12 ask for.
        findings = injection.screen(request.user_text)
        for hit in hits:
            findings = _merge_findings(
                findings, injection.screen(str(hit.get("text", "")))
            )
        if findings.flagged:
            metrics.record_injection(findings.matches)
            LOGGER.warning("injection_flagged", **findings.to_log())

        context = prompt_mod.build_context_block(
            hits, caller_facts=request.caller_facts, degraded=degraded
        )
        messages = prompt_mod.assemble(
            history=request.history, context=context, user_text=request.user_text
        )

        answered = False
        for _hop in range(self._limits.max_hops):
            if cancel is not None and cancel.is_set():
                yield _error(ErrorCode.VALIDATION, "The message was cancelled.")
                return

            self._enforce_input_cap(messages)
            state.streamed_answer = ""
            completion: Completion | None = None
            async for item in self._stream_one(messages, state, cancel):
                if isinstance(item, _Completion):
                    completion = item.result
                    break
                state.streamed_answer += (
                    item.text if isinstance(item, DeltaEvent) else ""
                )
                yield item
            if completion is None:
                raise LLMError("stream ended without a completion")
            if completion.tool_calls:
                # Text emitted before a tool call is reasoning, not an answer. Tell
                # the client to clear it, so the final answer is not appended onto
                # "I'll search for that..." chatter.
                if state.streamed_answer.strip():
                    state.pre_tool_chatter = True
                    state.streamed_answer = ""
                    yield DeltaEvent(text="", replace=True)
                messages.append(
                    prompt_mod.assistant_tool_calls(
                        text=completion.text, calls=completion.tool_calls
                    )
                )
                async for event in self._handle_tools(
                    completion.tool_calls, messages, tool_ctx, state, _hop
                ):
                    yield event
                    if isinstance(event, ConfirmRequiredEvent):
                        return
                    if isinstance(event, ErrorEvent):
                        return
                continue

            if not state.streamed_text and completion.text:
                # Re-emit the final text when the provider buffered it.
                state.streamed_answer = completion.text.replace("`", "")
                yield DeltaEvent(text=state.streamed_answer)
            answered = True
            break

        if not answered:
            raise TurnRejected(
                _error(
                    ErrorCode.BUDGET_EXCEEDED,
                    "I couldn't finish that answer. Try asking more directly.",
                )
            )

        # Re-check citations in code before closing the turn (spec 7.6 rule 2).
        # Tool results are the only source of `citation` events, so this catches the
        # other half: prose that names an id or course no tool returned.
        audit = citations.audit(
            state.streamed_answer,
            allowed_ids=state.grounded_ids
            | {citation.id.lower() for citation in state.citations},
            allowed_courses=state.grounded_courses
            | {
                citation.courseCode.upper()
                for citation in state.citations
                if citation.courseCode
            },
        )
        if not audit.clean:
            metrics.record_unbacked_citation(len(audit.unbacked_ids))
            LOGGER.warning("citation_unbacked", **audit.to_log())
            if citations.should_withhold(audit):
                # A fabricated id is not a citation, it is a claim about a thing
                # that does not exist. Withhold and say so, never echo the id.
                yield _error(
                    ErrorCode.VALIDATION,
                    "I couldn't verify one of the items I mentioned, so I'm not "
                    "going to guess. Try asking again and I'll search fresh.",
                )
                return

        yield DoneEvent(usage=state.usage())

    async def _handle_tools(
        self,
        calls: list[ToolCall],
        messages: list[dict[str, Any]],
        tool_ctx: ToolContext,
        state: TurnState,
        hop: int,
    ) -> AsyncIterator[SseEvent]:
        writes = [call for call in calls if self._is_write(call.name)]
        if writes:
            if len(writes) > 1:
                # One write per turn (spec 8.4): a user approves one thing at a time.
                yield _error(
                    ErrorCode.VALIDATION,
                    "I can only make one change at a time. Ask me again for the "
                    "second one.",
                )
                return
            if self._propose_write is not None:
                proposal = await self._propose_write(writes)
                if proposal is not None:
                    yield proposal
                    return
                # The proposal was invalid (bad date, empty title): nothing runs and
                # nothing is stored. Tell the user precisely, once.
                yield _error(
                    ErrorCode.VALIDATION,
                    "I couldn't prepare that change. Check the title, date and "
                    "details, then ask again.",
                )
                return
            yield _error(ErrorCode.FORBIDDEN, "I can't make that change from chat.")
            return

        if state.tool_calls + len(calls) > self._limits.max_tool_calls:
            raise TurnRejected(
                _error(
                    ErrorCode.BUDGET_EXCEEDED,
                    "That question needed too many lookups. Try narrowing it.",
                )
            )

        for call in calls:
            state.tool_calls += 1
            yield ToolCallEvent(tool=call.name, args=_safe_args(call.arguments))
            started = time.monotonic()
            with tracing_span("tool", tool=call.name, hop=hop):
                result = await self._execute(call, tool_ctx)
            elapsed_ms = int((time.monotonic() - started) * 1000)
            metrics.record_tool(call.name, result.ok)
            # Outcome, duration and status only: never the arguments (AGENTS.md 4.3).
            LOGGER.info(
                "tool_call",
                tool=call.name,
                tool_ms=elapsed_ms,
                outcome="ok" if result.ok else "error",
                error_code=result.error.code.value if result.error else None,
            )
            if result.error is not None and result.error.code is ErrorCode.AUTH_EXPIRED:
                yield ErrorEvent(
                    code=result.error.code.value,
                    userMessage=result.error.userMessage,
                )
                return
            # Record every id and course code the model actually saw, not just the
            # ones turned into citation events. Mentor cards, agenda rows and
            # comments carry ids and course codes without being citations, and an
            # answer that quotes one of those is grounded, not invented.
            _record_grounding(state, result)
            for citation in result.citations:
                if citation.id in state.seen_citation_ids:
                    continue
                state.seen_citation_ids.add(citation.id)
                state.citations.append(citation)
                yield CitationEvent(
                    kind=citation.kind,
                    id=citation.id,
                    title=citation.title,
                    url=citation.url,
                    courseCode=citation.courseCode,
                )
            messages.append(
                prompt_mod.tool_message(
                    call.tool_call_id, result.model_dump_json(exclude_none=True)
                )
            )

    def _enforce_input_cap(self, messages: list[dict[str, Any]]) -> None:
        count = self._llm.count_tokens(messages)
        if count > self._limits.max_input_tokens:
            raise TurnRejected(
                _error(
                    ErrorCode.BUDGET_EXCEEDED,
                    "This conversation is too long. Start a new chat.",
                )
            )

    def _is_write(self, name: str) -> bool:
        tool = self._registry.get(name)
        return tool is not None and tool.risk is Risk.WRITE

    def _log_prompt(self, messages: list[dict[str, Any]]) -> None:
        """LOG_PROMPTS, opt-in only.

        Truncated hard (120 chars per message, 12 messages) and passed through the
        same scrubber as every other log line, so a token that somehow reached the
        prompt still cannot reach the log.
        """
        from app.guard.redact import scrub

        condensed = [
            {
                "role": str(message.get("role")),
                "content": str(message.get("content"))[:120],
            }
            for message in messages[-12:]
        ]
        LOGGER.debug("prompt_snapshot", messages=scrub(condensed))

    async def _execute(self, call: ToolCall, ctx: ToolContext) -> ToolResult:
        tool = self._registry.get(call.name)
        if tool is None:
            # Unknown tool names are a model error, never an upstream call.
            return ToolResult(
                ok=False,
                error=ErrorInfo(
                    code=ErrorCode.VALIDATION,
                    userMessage="I can't do that from chat.",
                ),
            )
        if tool.risk is Risk.WRITE:  # defensive: callers filter earlier
            return ToolResult(
                ok=False,
                error=ErrorInfo(
                    code=ErrorCode.FORBIDDEN, userMessage="That needs approval."
                ),
            )
        try:
            tool.validate_args(call.arguments)
        except ValueError:
            return ToolResult(
                ok=False,
                error=ErrorInfo(
                    code=ErrorCode.VALIDATION,
                    userMessage="I need a different detail for that.",
                ),
            )
        try:
            result: ToolResult = await tool.handler(ctx, call.arguments)
        except AuthExpired as exc:
            return ToolResult(ok=False, error=exc.info())
        except UpstreamError as exc:
            return error_result(exc)
        return result

    async def _stream_one(
        self,
        messages: list[dict[str, Any]],
        state: TurnState,
        cancel: asyncio.Event | None,
    ) -> AsyncIterator[SseEvent | _Completion]:
        """Stream one LLM call. Yields deltas; a `_Completion` item ends it."""
        if self._log_prompts:
            self._log_prompt(messages)
        with tracing_span("llm", message_count=len(messages)):
            stream = self._llm.stream(
                messages,
                tools=[tool.schema for tool in self._registry.values()],
                timeout=self._limits.llm_timeout_seconds,
                max_tokens=self._limits.max_output_tokens,
            )
            async for chunk in stream:
                if isinstance(chunk, Completion):
                    state.input_tokens += chunk.input_tokens
                    state.output_tokens += chunk.output_tokens
                    state.streamed_text = bool(chunk.text)
                    metrics.record_tokens(chunk.input_tokens, chunk.output_tokens)
                    yield _Completion(chunk)
                    return
                if cancel is not None and cancel.is_set():
                    raise TurnRejected(_error(ErrorCode.VALIDATION, "Cancelled."))
                state.streamed_text = True
                # Backticks would render as code in the chat; the prompt forbids them too.
                yield DeltaEvent(text=chunk.replace("`", ""))
        raise LLMError("stream ended without a completion")


@dataclass(frozen=True, slots=True)
class _Completion:
    result: Completion


def _merge_findings(
    first: injection.ScreenResult, second: injection.ScreenResult
) -> injection.ScreenResult:
    if not second.flagged:
        return first
    merged = tuple(dict.fromkeys((*first.matches, *second.matches)))
    return injection.ScreenResult(True, merged)


# Fields inside a tool payload that name something the model can legitimately
# repeat: ids it can link, and course codes it can mention.
_GROUNDING_ID_KEYS = ("id", "resourceId", "userId", "discussionId", "mentorId")
_GROUNDING_COURSE_KEYS = ("courseCode", "courseCodes", "course_code")


def _record_grounding(state: TurnState, result: ToolResult) -> None:
    """Collect every id and course code present in a tool result.

    The citation audit exists to catch an answer that names something the model was
    never given. Ids and course codes returned by any tool count as given, even when
    they are not citations (a mentor card's course, an agenda row's resource).
    """
    for row in result.data:
        _harvest(row, state)
    _harvest(result.meta, state)


def _harvest(node: object, state: TurnState) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key in _GROUNDING_ID_KEYS and isinstance(value, str):
                state.grounded_ids.add(value.lower())
            elif key in _GROUNDING_COURSE_KEYS:
                for code in _as_codes(value):
                    state.grounded_courses.add(code)
            elif isinstance(value, dict | list):
                _harvest(value, state)
    elif isinstance(node, list):
        for item in node:
            _harvest(item, state)


def _as_codes(value: object) -> list[str]:
    if isinstance(value, str):
        return [value.upper()]
    if isinstance(value, list):
        return [item.upper() for item in value if isinstance(item, str)]
    return []


def _safe_args(args: dict[str, Any]) -> dict[str, Any]:
    """Streamed to the browser and to logs: never a token."""
    return {key: value for key, value in args.items() if key.lower() != "token"}
