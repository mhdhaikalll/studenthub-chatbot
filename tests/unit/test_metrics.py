"""Metrics and tracing wiring (spec 12), including the live /metrics export."""

from __future__ import annotations

import httpx
import pytest
from asgi_lifespan import LifespanManager

from app.main import create_app
from app.obs import metrics
from app.obs.tracing import reset_for_tests, span
from tests.unit.test_app import make_settings
from tests.unit.test_writes import FakeRedis

SPEC_METRICS = [
    "chat_turns_total",
    "chat_turn_duration_seconds",
    "tool_calls_total",
    "upstream_errors_total",
    "llm_tokens_total",
    "budget_rejections_total",
    "ingest_lag_seconds",
]


def test_every_spec_metric_is_registered() -> None:
    """The names in spec 12 exist as Prometheus series."""
    from prometheus_client import REGISTRY

    exported = set(REGISTRY._names_to_collectors)
    for name in SPEC_METRICS:
        # Histograms export `_bucket`, `_sum`, `_count`; the base name is the collector.
        assert name in exported or f"{name}_total" in exported, name


def test_recorders_are_callable_and_never_raise() -> None:
    metrics.record_turn("done", 1.2)
    metrics.record_turn("error", 0.4)
    metrics.record_tool("search_resources", True)
    metrics.record_tool("my_agenda", False)
    metrics.record_upstream_error(429)
    metrics.record_upstream_error(None)  # transport failure
    metrics.record_tokens(100, 20)
    metrics.record_tokens(0, 0)  # no-op, must not explode
    metrics.record_budget_rejection("limit_day")
    metrics.record_injection(("override_instructions", "envelope_break"))
    metrics.record_unbacked_citation(2)
    metrics.record_ingest_lag(30.0)


def test_labels_stay_bounded() -> None:
    """No free-text label: statuses and enum-like reasons only."""
    from prometheus_client import REGISTRY

    labels: set[str] = set()
    for collector in list(REGISTRY._collector_to_names):
        # Not every collector keeps `_metrics` (the platform ones do not).
        series = getattr(collector, "_metrics", None)
        if isinstance(series, dict):
            for metric in series.values():
                labels.update(getattr(metric, "_labelnames", ()))
    # Anything outside this set would mean a free-text label (a query, an id).
    assert labels <= {
        "outcome",
        "tool",
        "status",
        "kind",
        "reason",
        "pattern",
        "method",
        "handler",
        "path",
        "status_code",
    }


async def test_metrics_endpoint_exports_the_domain_series(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as main_module

    monkeypatch.setattr(main_module.Redis, "from_url", lambda *a, **k: FakeRedis())
    app = create_app(
        make_settings(BUDGET_TURNS_PER_MIN="100", BUDGET_TURNS_PER_DAY="100")
    )
    metrics.record_turn("done", 2.0)
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://chat.test"
        ) as http:
            body = (await http.get("/metrics")).text
    for name in SPEC_METRICS:
        assert name in body, name


def test_tracing_is_inert_without_an_endpoint() -> None:
    reset_for_tests()
    with span("turn", turn_id="t1") as current:
        current.set_attribute("outcome", "done")
        current.record_exception(RuntimeError("x"))


def test_tracing_configures_once_and_is_idempotent() -> None:
    from app.obs import tracing

    reset_for_tests()
    tracing.configure_tracing(None)
    first = tracing.tracer()
    tracing.configure_tracing(None)  # second call must not raise or replace
    assert tracing.tracer() is first
    reset_for_tests()


def test_span_attributes_are_ids_and_counts_only() -> None:
    """Spans may carry ids and counts; never message text (AGENTS.md 2.3)."""
    recorded: list[tuple[str, object]] = []

    class FakeSpan:
        def set_attribute(self, key: str, value: object) -> None:
            recorded.append((key, value))

        def record_exception(self, _exc: BaseException) -> None:
            return None

    class _Ctx:
        def __enter__(self) -> FakeSpan:
            return FakeSpan()

        def __exit__(self, *_args: object) -> None:
            return None

    class FakeTracer:
        def start_as_current_span(self, _name: str, **_kw: object) -> _Ctx:
            return _Ctx()

    import app.obs.tracing as tracing

    tracing.reset_for_tests()
    tracing._TRACER = FakeTracer()  # type: ignore[attr-defined]
    try:
        with span("llm", message_count=3, prompt=None) as current:
            current.set_attribute("hop", 2)
    finally:
        tracing.reset_for_tests()
    # A None attribute is skipped; only real values are recorded.
    assert ("message_count", 3) in recorded
    assert ("hop", 2) in recorded
    assert "prompt" not in [key for key, _ in recorded]
