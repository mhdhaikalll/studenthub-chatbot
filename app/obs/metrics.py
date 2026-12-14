"""The metrics spec 12 asks for, in one place.

`/metrics` is already exposed by `prometheus-fastapi-instrumentator`; this adds
the domain series on top of the HTTP defaults. Every record call is wrapped so a
metrics bug can never break a turn.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

from prometheus_client import Counter, Histogram

CHAT_TURNS = Counter(
    "chat_turns_total",
    "Chat turns by terminal outcome.",
    ["outcome"],  # done | error | rejected | refused
)

TURN_DURATION = Histogram(
    "chat_turn_duration_seconds",
    "Wall-clock duration of one turn.",
    # p95 target is 6 s (plan P5); buckets cluster around it.
    buckets=(0.5, 1, 2, 3, 4, 6, 8, 12, 20, 30),
)

TOOL_CALLS = Counter(
    "tool_calls_total",
    "Tool executions by tool and outcome.",
    ["tool", "outcome"],  # ok | error
)

UPSTREAM_ERRORS = Counter(
    "upstream_errors_total",
    "Upstream failures by HTTP status.",
    ["status"],
)

LLM_TOKENS = Counter(
    "llm_tokens_total",
    "Tokens used, by kind.",
    ["kind"],  # in | out
)

BUDGET_REJECTIONS = Counter(
    "budget_rejections_total",
    "Turns refused before they started.",
    ["reason"],
)

INGEST_LAG = Histogram(
    "ingest_lag_seconds",
    "Age of the newest indexed resource when an ingest pass finishes.",
    buckets=(60, 300, 900, 3600, 21600, 86400),
)

UNBACKED_CITATIONS = Counter(
    "citation_unbacked_total",
    "Answer references to ids or course codes no tool returned.",
)

INJECTION_DETECTIONS = Counter(
    "injection_detections_total",
    "Retrieved or user text that matched an injection heuristic.",
    ["pattern"],
)

# Histogram label value for a status we never saw: keeps the label cardinality
# bounded to statuses, never to URLs or ids.
_TRANSPORT: Final = "transport"


def _safe(emit: Callable[[], Any]) -> None:
    """Run one metric update; a metrics bug must never break a turn."""
    try:
        emit()
    except Exception:
        return


def record_turn(outcome: str, seconds: float) -> None:
    _safe(lambda: CHAT_TURNS.labels(outcome=outcome).inc())
    _safe(lambda: TURN_DURATION.observe(seconds))


def record_tool(tool: str, ok: bool) -> None:
    _safe(lambda: TOOL_CALLS.labels(tool=tool, outcome="ok" if ok else "error").inc())


def record_upstream_error(status: int | None) -> None:
    label = str(status) if status is not None else _TRANSPORT
    _safe(lambda: UPSTREAM_ERRORS.labels(status=label).inc())


def record_tokens(input_tokens: int, output_tokens: int) -> None:
    if input_tokens:
        _safe(lambda: LLM_TOKENS.labels(kind="in").inc(input_tokens))
    if output_tokens:
        _safe(lambda: LLM_TOKENS.labels(kind="out").inc(output_tokens))


def record_budget_rejection(reason: str) -> None:
    _safe(lambda: BUDGET_REJECTIONS.labels(reason=reason).inc())


def record_injection(patterns: tuple[str, ...] | list[str]) -> None:
    for pattern in patterns:
        record_injection_one(str(pattern))


def record_injection_one(pattern: str) -> None:
    _safe(lambda: INJECTION_DETECTIONS.labels(pattern=pattern).inc())


def record_unbacked_citation(count: int) -> None:
    if count:
        _safe(lambda: UNBACKED_CITATIONS.inc(count))


def record_ingest_lag(seconds: float) -> None:
    _safe(lambda: INGEST_LAG.observe(seconds))
