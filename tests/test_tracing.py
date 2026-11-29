"""Tracing (Batch B, docs/FIXES_NOTES.md): one turn yields a span tree
agent.turn -> gen_ai.generate / policy.evaluate / gen_ai.execute_tool,
with GenAI semantic-convention attributes."""
from __future__ import annotations

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from tests.test_policy import RETRIEVE, call, make

_EXPORTER = InMemorySpanExporter()


@pytest.fixture(scope="module", autouse=True)
def provider():
    # The global provider can be set only once per process.
    current = trace.get_tracer_provider()
    if not isinstance(current, TracerProvider):
        tp = TracerProvider()
        tp.add_span_processor(SimpleSpanProcessor(_EXPORTER))
        trace.set_tracer_provider(tp)
    else:
        current.add_span_processor(SimpleSpanProcessor(_EXPORTER))
    yield


async def test_one_turn_produces_a_span_tree():
    _EXPORTER.clear()
    h = await make([call("docrag.retrieve_chunks", **RETRIEVE)])
    await h.run(conversation_id="traced", context={"tenant_id": "acme"})
    await h.close()

    spans = {s.name: s for s in _EXPORTER.get_finished_spans()}
    assert {"agent.turn", "gen_ai.generate", "policy.evaluate", "gen_ai.execute_tool"} <= set(spans)

    turn = spans["agent.turn"]
    assert turn.attributes["gen_ai.conversation.id"] == "traced"
    assert turn.attributes["agent.stop_reason"] == "completed"
    for child in ("gen_ai.generate", "policy.evaluate", "gen_ai.execute_tool"):
        assert spans[child].context.trace_id == turn.context.trace_id
    # Tool calls run inside asyncio.gather tasks: they must still be
    # parented under the turn (context propagates into each task).
    for child in ("gen_ai.generate", "policy.evaluate", "gen_ai.execute_tool"):
        assert spans[child].parent is not None
    assert spans["gen_ai.generate"].parent.span_id == turn.context.span_id
    assert spans["gen_ai.execute_tool"].parent.span_id == turn.context.span_id
    assert "policy.reason" not in spans["policy.evaluate"].attributes
    llm = spans["gen_ai.generate"]
    assert llm.attributes["gen_ai.usage.input_tokens"] == 10
    assert spans["gen_ai.execute_tool"].attributes["gen_ai.tool.name"] == "docrag.retrieve_chunks"
    assert spans["policy.evaluate"].attributes["policy.allowed"] is True


async def test_tracing_is_off_by_default(monkeypatch):
    from backend.observability import tracing
    monkeypatch.delenv("OTEL_TRACING_ENABLED", raising=False)
    monkeypatch.setattr(tracing, "_configured", False)
    assert tracing.configure_tracing() is False
