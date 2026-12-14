"""`POST /chat` (SSE), `POST /chat/cancel` (spec §9.1).

Everything that can be checked before the stream opens returns a normal HTTP
status. Once the stream is open, failures are `error` events, because an SSE
consumer cannot read a status code any more.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import Redis

from app.agent.confirm import (
    PendingMismatch,
    PendingNotFound,
    PendingStore,
)
from app.agent.execute import execute_approved
from app.agent.loop import AgentLoop, TurnLimits, TurnRequest
from app.agent.messages import (
    ConfirmRequiredEvent,
    DeltaEvent,
    DoneEvent,
    ErrorEvent,
    ToolCallEvent,
    Usage,
    encode,
)
from app.agent.tools import ToolContext, is_registered
from app.agent.writes import InvalidWrite, summarize
from app.api.session_store import SessionForbidden, SessionNotFound, SessionStore
from app.auth.deps import AuthDep, SettingsDep
from app.auth.token import user_hash
from app.clients.errors import ErrorCode
from app.clients.personal import PersonalClient
from app.clients.writes import WriteClient
from app.guard.budget import BudgetGuard
from app.guard.turns import REGISTRY
from app.llm.client import ToolCall
from app.obs import metrics
from app.obs.logging import LOGGER, bind_contextvars, clear_contextvars

router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=4000)
    sessionId: str | None = Field(default=None, max_length=64)


class ConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sessionId: str = Field(min_length=1, max_length=64)
    toolCallId: str = Field(min_length=1, max_length=64)
    approved: bool


class CancelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turnId: str = Field(min_length=1, max_length=64)


def _pepper(settings: Any) -> str:
    secret = settings.session_pepper or settings.session_key
    return str(secret.get_secret_value())


def _store(redis: Redis, settings: Any) -> SessionStore:
    return SessionStore(redis, ttl_seconds=settings.session_ttl_seconds)


def _loop(settings: Any, *, propose_write: Any = None) -> AgentLoop:
    from app.llm.litellm_client import LiteLLMClient

    llm = LiteLLMClient(
        model=settings.llm_model,
        api_key=settings.llm_api_key.get_secret_value(),
        provider=settings.llm_provider,
        api_base=settings.llm_base_url,
    )
    limits = TurnLimits(
        max_hops=settings.max_hops,
        max_tool_calls=settings.max_tool_calls,
        max_input_tokens=settings.max_input_tokens,
        max_output_tokens=settings.max_output_tokens,
        wall_clock_seconds=settings.turn_timeout_seconds,
    )
    return AgentLoop(
        llm,
        limits=limits,
        propose_write=propose_write,
        log_prompts=bool(settings.log_prompts),
    )


async def _load_caller_facts(tool_ctx: ToolContext, settings: Any) -> dict[str, Any]:
    """Build the caller-context block from the caller's own profile.

    Whitelisted through `prompt.caller_facts`, so email and student id never enter
    a prompt. Returns {} on any failure: the model can still call `my_profile`, and
    a slow profile endpoint must not block a turn.
    """
    from app.agent.prompt import caller_facts

    personal = tool_ctx.personal
    if personal is None:
        return {}
    try:
        me = await asyncio.wait_for(
            personal.get_me(tool_ctx.token), timeout=settings.upstream_timeout_seconds
        )
    except Exception:
        LOGGER.info("caller_facts_unavailable")
        return {}
    facts = caller_facts(me.model_dump())
    return {key: value for key, value in facts.items() if value is not None}


def _retriever(
    settings: Any, client: Any, *, embedder: Any, vectors: Any, lexical: Any = None
) -> Any:
    """Metadata + vector retrieval for one turn (P2).

    Takes the process-wide embedder and store from `app.state`. Building a fresh
    embedder per turn silently ignored the `EMBEDDING_*` settings (it reused the
    LLM ones), so the readiness probe and a real turn could disagree about which
    provider was in use.
    """
    from app.api.retrieval_turn import TurnRetrieval

    return TurnRetrieval(
        client=client,
        embedder=embedder,
        vectors=vectors,
        rerank_enabled=bool(settings.rerank_enabled),
        mode=str(settings.retrieval_mode),
        lexical=lexical,
    )


def _sse_headers(session_id: str, turn_id: str) -> dict[str, str]:
    return {
        "Cache-Control": "no-cache, no-transform",
        # nginx: without this an intermediary buffers the stream and the chat
        # looks frozen (§13.4 item 1).
        "X-Accel-Buffering": "no",
        "Connection": "keep-alive",
        "X-Session-Id": session_id,
        "X-Turn-Id": turn_id,
    }


@router.post("")
async def chat(
    body: ChatRequest,
    request: Request,
    auth: AuthDep,
    settings: SettingsDep,
) -> StreamingResponse:
    redis: Redis | None = getattr(request.app.state, "redis", None)
    client = getattr(request.app.state, "client", None)
    if redis is None or client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "UPSTREAM_UNAVAILABLE",
                "userMessage": "Chat is unavailable.",
            },
        )

    hashed = user_hash(auth.sub, _pepper(settings))
    store = _store(redis, settings)
    try:
        session = await store.get_or_create(body.sessionId, hashed)
    except SessionForbidden:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "FORBIDDEN",
                "userMessage": "This conversation is not yours.",
            },
        ) from None
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "UPSTREAM_UNAVAILABLE",
                "userMessage": "Chat is unavailable right now.",
            },
        ) from None

    turn_id = uuid.uuid4().hex
    budget = BudgetGuard(
        redis,
        per_minute=settings.budget_turns_per_min,
        per_day=settings.budget_turns_per_day,
    )
    decision = await budget.check_and_acquire(hashed, turn_id)
    if not decision.allowed:
        metrics.record_budget_rejection(
            decision.reason.value if decision.reason else "unknown"
        )
        LOGGER.info("budget_rejected", reason=decision.reason)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "code": ErrorCode.BUDGET_EXCEEDED.value,
                "userMessage": decision.user_message,
            },
            headers={
                "Retry-After": str(decision.retry_after or 30),
                "X-Session-Id": session.session_id,
            },
        )

    cancel_event = REGISTRY.register(turn_id)
    retriever = _retriever(
        settings,
        client,
        embedder=getattr(request.app.state, "embedder", None),
        vectors=getattr(request.app.state, "vectors", None),
        lexical=getattr(request.app.state, "lexical", None),
    )
    confirm_store = PendingStore(redis)
    tool_ctx = ToolContext(
        token=auth.token, client=client, personal=PersonalClient(client)
    )
    history = session.history()

    # Caller facts are fetched once and reused for the session TTL, so "how many
    # points do I have?" costs no tool round trip. Fetched before the turn so the
    # very first question benefits. A failure is not fatal: the model can still
    # call my_profile itself.
    if not session.caller:
        caller = await _load_caller_facts(tool_ctx, settings)
        if caller:
            session.caller = caller
            # Best effort: the facts are an optimisation, and the session is saved
            # again at the end of the turn anyway.
            with contextlib.suppress(Exception):
                await store.save(session)

    # The proposer runs inside the event loop and stores the pending write, so an
    # approval can find it after this stream has closed. Validation happens here,
    # not in the model's prose: `humanSummary` describes exactly the stored call.
    async def propose(calls: list[ToolCall]) -> ConfirmRequiredEvent | None:
        call = calls[0]
        try:
            validated = summarize(call.name, call.arguments)
        except InvalidWrite as exc:
            LOGGER.info("write_proposal_invalid", tool=call.name, reason=str(exc))
            return None
        pending = await confirm_store.put(
            session_id=session.session_id,
            user_hash=hashed,
            tool=validated.tool,
            args=validated.args,
            human_summary=validated.human_summary,
        )
        LOGGER.info("write_proposed", tool=pending.tool)
        return ConfirmRequiredEvent(
            toolCallId=pending.tool_call_id,
            tool=pending.tool,
            # Echo only the validated, public arguments: never a token.
            args=dict(validated.args),
            humanSummary=pending.human_summary,
        )

    # Bind before the generator runs, so the very first hop's tool logs carry the
    # turn id (AGENTS.md 4.3). The user hash is truncated: correlatable, one-way.
    clear_contextvars()
    bind_contextvars(turn_id=turn_id, user_hash=hashed[:12])

    async def frames() -> AsyncIterator[str]:
        answer: list[str] = []
        terminal = False
        last_error: ErrorEvent | None = None
        turn_started = time.monotonic()
        try:
            request_obj = TurnRequest(
                user_text=body.message,
                history=history,
                caller_facts=session.caller or None,
                retrieve=lambda query: retriever(auth.token, query),
                # Hybrid, or a content index the operator enabled, can be partial;
                # plain keyword mode is whole.
                degraded_on_failure=str(settings.retrieval_mode) == "hybrid"
                or bool(settings.lexical_index_enabled),
            )
            turn_loop = _loop(settings, propose_write=propose)
            async for event in turn_loop.run(
                request_obj, tool_ctx, cancel=cancel_event
            ):
                if isinstance(event, DeltaEvent):
                    answer.append(event.text)
                if isinstance(event, ErrorEvent):
                    last_error = event
                # A tool name the registry does not hold is never shown to the UI:
                # the loop refuses it, and echoing it only hints at forbidden tools.
                if isinstance(event, ToolCallEvent) and not is_registered(event.tool):
                    continue
                yield encode(event)
                terminal = terminal or isinstance(event, DoneEvent | ErrorEvent)
            if not terminal:
                # Defensive: a producer that ended without a terminal event must
                # still close the stream with done, never leave it hanging.
                yield encode(DoneEvent(usage=Usage()))
        finally:
            LOGGER.info("turn_finished", terminal=terminal)
            # Outcome is what the client saw: done, error, or nothing (cancelled).
            outcome = (
                "error"
                if last_error is not None
                else "done"
                if terminal
                else "cancelled"
            )
            metrics.record_turn(outcome, time.monotonic() - turn_started)
            clear_contextvars()
            REGISTRY.unregister(turn_id)
            await budget.release(hashed, turn_id)
            await _persist(store, session, body.message, "".join(answer))

    return StreamingResponse(
        frames(),
        media_type="text/event-stream",
        headers=_sse_headers(session.session_id, turn_id),
    )


async def _persist(
    store: SessionStore, session: Any, question: str, answer: str
) -> None:
    """Save the turn, unless it produced nothing (cancel, auth failure, error)."""
    if not answer.strip():
        return
    session.append_turn("user", question)
    session.append_turn("assistant", answer)
    try:
        await store.save(session)
    except Exception:
        return


@router.post("/confirm")
async def confirm(
    body: ConfirmRequest,
    request: Request,
    auth: AuthDep,
    settings: SettingsDep,
) -> JSONResponse:
    """Approve or reject a pending write (spec 8.4). The only write path.

    Status mapping: 403 when the pending write belongs to someone else, 409 when
    it is gone/expired/already approved or the toolCallId does not match, 204 on
    a successful rejection, 200 with the result on a successful write.
    """
    redis: Redis | None = getattr(request.app.state, "redis", None)
    client = getattr(request.app.state, "client", None)
    if redis is None or client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "UPSTREAM_UNAVAILABLE",
                "userMessage": "Chat is unavailable.",
            },
        )

    store = _store(redis, settings)
    hashed = user_hash(auth.sub, _pepper(settings))
    try:
        session = await store.get(body.sessionId, hashed)  # owner check first
    except SessionForbidden:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "FORBIDDEN",
                "userMessage": "This conversation is not yours.",
            },
        ) from None
    except SessionNotFound:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "NOT_FOUND",
                "userMessage": "This conversation has expired.",
            },
        ) from None
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "UPSTREAM_UNAVAILABLE",
                "userMessage": "Chat is unavailable.",
            },
        ) from None

    clear_contextvars()
    bind_contextvars(user_hash=hashed[:12])
    pending_store = PendingStore(redis)
    try:
        try:
            pending = await pending_store.claim(
                session_id=session.session_id,
                tool_call_id=body.toolCallId,
                user_hash=hashed,
            )
        except PendingMismatch:
            LOGGER.info("confirm_forbidden")
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "code": "FORBIDDEN",
                    "userMessage": "That is not yours to approve.",
                },
            ) from None
        except PendingNotFound:
            # Expired, already approved, or a toolCallId from another proposal:
            # either way there is nothing left to run.
            LOGGER.info("confirm_stale")
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "VALIDATION",
                    "userMessage": "That approval has expired. Ask again.",
                },
            ) from None

        if not body.approved:
            # The approval is consumed either way, so a Cancel cannot be replayed.
            LOGGER.info("write_rejected", tool=pending.tool)
            session.append_turn("assistant", f"Cancelled: {pending.tool}.")
            await store.save(session)
            return JSONResponse({"approved": False, "executed": False})

        if pending.is_stale():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "VALIDATION",
                    "userMessage": "That approval has expired. Ask again.",
                },
            )

        result = await execute_approved(
            WriteClient(
                request.app.state.http,
                settings.api_base_url,
                settings.upstream_timeout_seconds,
            ),
            auth.token,
            pending.tool,
            pending.args,
        )
        LOGGER.info(
            "write_executed",
            tool=pending.tool,
            ok=result.ok,
            error_code=result.error.code.value if result.error else None,
        )

        # Persist a short, factual record of what happened, never the model's guess.
        note = (
            f"Done: {pending.human_summary.rstrip('?')}."
            if result.ok
            else f"Could not complete: {pending.human_summary.rstrip('?')}."
        )
        session.append_turn("assistant", note)
        await store.save(session)

        if not result.ok:
            payload = result.model_dump(exclude_none=True)
            return JSONResponse(payload, status_code=422)
        return JSONResponse(result.model_dump(exclude_none=True))
    finally:
        clear_contextvars()


@router.post("/cancel")
async def cancel(body: CancelRequest) -> JSONResponse:
    # Ownership is implied: the registry only holds this process's in-flight turns,
    # and turn ids are unguessable; a wrong id is a harmless no-op.
    cancelled = REGISTRY.cancel(body.turnId)
    return JSONResponse({"cancelled": cancelled})
