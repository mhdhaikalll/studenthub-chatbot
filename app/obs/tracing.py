"""OpenTelemetry spans per turn, upstream call, LLM call and tool (spec 12).

The OTLP SDK is optional at runtime: with no `OTEL_EXPORTER_OTLP_ENDPOINT` set,
`tracer()` returns a tracer whose spans are inert, so nothing is exported and no
extra dependency is required to run the service. When an endpoint is set, one
trace per turn carries spans named `retrieval`, `upstream`, `llm` and `tool`.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_TRACER: Any = None


class _NullSpan:
    def set_attribute(self, _key: str, _value: Any) -> None:
        return None

    def record_exception(self, _exc: BaseException) -> None:
        return None


class _NullTracer:
    @contextmanager
    def start_as_current_span(self, _name: str, **_: Any) -> Iterator[_NullSpan]:
        yield _NullSpan()


def configure_tracing(
    endpoint: str | None, service_name: str = "studenthub-chatbot"
) -> None:
    """Set up OTLP export once, if an endpoint is configured. Safe to call twice."""
    global _TRACER
    if _TRACER is not None:
        return
    if not endpoint:
        _TRACER = _NullTracer()
        return
    try:
        # Optional dependency: only imported when tracing is switched on.
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import (
            BatchSpanProcessor,
        )

        provider = TracerProvider(
            resource=Resource.create({"service.name": service_name})
        )
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint))
        )
        trace.set_tracer_provider(provider)
        _TRACER = trace.get_tracer(service_name)
    except Exception:
        _TRACER = _NullTracer()


def tracer() -> Any:
    return _TRACER if _TRACER is not None else _NullTracer()


def reset_for_tests() -> None:
    """Test seam: forget the configured tracer so a test can install its own."""
    global _TRACER
    _TRACER = None


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[Any]:
    """A span with attributes, or an inert span when tracing is off."""
    with tracer().start_as_current_span(name) as current:
        for key, value in attributes.items():
            if value is not None:
                current.set_attribute(key, value)
        yield current
