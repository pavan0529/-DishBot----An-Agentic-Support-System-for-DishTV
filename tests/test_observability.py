"""Phoenix tracing, tested with an in-memory exporter (no Phoenix server needed)."""
import pytest
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.core.config import Settings
from app.core.tracing import instrument, setup_tracing
from app.agents.workflow import DishBotWorkflow


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    import opentelemetry.trace as otel
    # one global provider per process: only set it if nobody did
    otel.set_tracer_provider(provider)
    instrument(provider)
    yield exporter
    LlamaIndexInstrumentor().uninstrument()


async def test_supervisor_routing_llm_and_retrieval_are_traced(spans, deps):
    deps.llm.calls = []
    await DishBotWorkflow(deps).chat(user_id="u", conversation_id="c", message="What does TechChefz do?")
    finished = spans.get_finished_spans()
    names = [s.name for s in finished]
    route = [s for s in finished if s.name == "supervisor.route"]
    assert route and route[0].attributes["dishbot.intent"] == "company_info"
    kinds = {s.attributes.get("openinference.span.kind") for s in finished}
    assert {"LLM", "RETRIEVER"} <= kinds or any("llm" in n.lower() or "retriev" in n.lower() for n in names)


async def test_no_secret_in_any_span(spans, deps):
    await DishBotWorkflow(deps).chat(user_id="u", conversation_id="c", message="Hello there")
    dump = str([(s.name, dict(s.attributes)) for s in spans.get_finished_spans()])
    assert "sk-test-not-real" not in dump


def test_tracing_is_off_by_default():
    assert setup_tracing(Settings(_env_file=None)) is False


def test_tracing_setup_uses_the_configured_endpoint_and_never_crashes(monkeypatch):
    import phoenix.otel
    seen = {}

    def fake_register(**kwargs):
        seen.update(kwargs)
        return TracerProvider()

    monkeypatch.setattr("app.core.tracing.collector_reachable", lambda endpoint: True)
    monkeypatch.setattr(phoenix.otel, "register", fake_register)
    monkeypatch.setattr("app.core.tracing.instrument", lambda provider: None)
    on = Settings(_env_file=None, phoenix_enabled=True)
    assert setup_tracing(on) is True
    assert seen["endpoint"] == "http://localhost:6006/v1/traces" and seen["project_name"] == "dishbot"

    def broken(**kwargs):
        raise RuntimeError("collector down")

    monkeypatch.setattr(phoenix.otel, "register", broken)
    assert setup_tracing(on) is False  # the app keeps working without tracing


def test_unreachable_collector_disables_export(monkeypatch):
    monkeypatch.setattr("app.core.tracing.collector_reachable", lambda endpoint: False)
    assert setup_tracing(Settings(_env_file=None, phoenix_enabled=True)) is False
