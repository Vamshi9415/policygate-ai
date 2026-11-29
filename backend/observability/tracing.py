# backend/observability/tracing.py
"""
Tracing for the agent: one span per user turn, LLM call, policy decision
and tool execution, so a slow or failing conversation can be read as a
timeline ("turn -> llm.generate 3.1 s -> policy 2 ms -> tool docrag... 0.4 s").

Built on the OpenTelemetry *API*.  Standard attributes use the GenAI
semantic-convention names (``gen_ai.request.model``,
``gen_ai.usage.input_tokens``, ``gen_ai.tool.name`` ...), so any OTel backend
understands them - Arize Phoenix, Langfuse, Jaeger, Grafana Tempo.  Project
specific attributes live under ``agent.*`` / ``policy.*`` rather than the
reserved ``gen_ai.*`` namespace.  Span attributes never carry prompt text,
tool arguments or policy reason text (which can quote arguments).

Off by default and zero-cost when off: without configuration the OTel API
hands out no-op spans.  Enable with environment variables:

    OTEL_TRACING_ENABLED=true
    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317   # OTLP/gRPC collector
    OTEL_SERVICE_NAME=guarded-ai-agent                  # optional
    OTEL_TRACING_CONSOLE=true                           # optional: print spans

Dependency direction: this module imports nothing from the rest of the
backend.  Other layers import *it* (a leaf utility), so adding tracing
never couples, say, the tool loop to the policy package.
See docs/FIXES_NOTES.md (Batch B).
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

logger = logging.getLogger(__name__)

_TRACER_NAME = "integrated_ai_platform"
_configured = False


def _truthy(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def configure_tracing() -> bool:
    """Install an OTel TracerProvider if tracing is enabled.  Idempotent.

    Returns True when spans will actually be exported.  Never raises: a
    tracing misconfiguration must not stop the application from starting.
    """
    global _configured
    if _configured:
        return True
    if not _truthy("OTEL_TRACING_ENABLED"):
        return False
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

        provider = TracerProvider(resource=Resource.create(
            {"service.name": os.getenv("OTEL_SERVICE_NAME", "guarded-ai-agent")}
        ))
        if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip():
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        if _truthy("OTEL_TRACING_CONSOLE"):
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
        _configured = True
        logger.info("OpenTelemetry tracing enabled.")
        return True
    except Exception:
        logger.warning("Could not enable OpenTelemetry tracing; continuing without it.",
                       exc_info=True)
        return False


def shutdown_tracing() -> None:
    """Flush buffered spans on shutdown (no-op when tracing is off)."""
    provider = trace.get_tracer_provider()
    shutdown = getattr(provider, "shutdown", None)
    if callable(shutdown):
        try:
            shutdown()
        except Exception:
            logger.debug("Tracer shutdown failed.", exc_info=True)


def _clean(attributes: dict[str, Any]) -> dict[str, Any]:
    """OTel accepts only str/bool/int/float (or sequences of them); drop None."""
    out: dict[str, Any] = {}
    for key, value in attributes.items():
        if value is None:
            continue
        out[key] = value if isinstance(value, (str, bool, int, float)) else str(value)
    return out


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[Span]:
    """Start a span as the current span; record an exception if one escapes.

    Attribute keys may use dots by passing a dict: ``span("x", **{"a.b": 1})``.
    """
    tracer = trace.get_tracer(_TRACER_NAME)
    with tracer.start_as_current_span(name, attributes=_clean(attributes)) as current:
        try:
            yield current
        except BaseException as exc:
            current.record_exception(exc)
            current.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise


def set_attributes(current: Span, **attributes: Any) -> None:
    current.set_attributes(_clean(attributes))
