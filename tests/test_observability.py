import pytest
from langchain_core.messages import AIMessage

from wastewater_copilot import observability
from wastewater_copilot.graph import build_graph, make_deepseek_chat, run_turn
from wastewater_copilot.config import Settings


@pytest.mark.anyio
async def test_turn_exports_nested_metadata_only(monkeypatch):
    langfuse = pytest.importorskip("langfuse")
    import langchain_openai
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    client = langfuse.Langfuse(
        public_key="pk-lf-copilot-test", secret_key="sk-lf-not-a-real-key",
        tracer_provider=TracerProvider(), span_exporter=exporter,
    )
    monkeypatch.setattr(observability, "_client", lambda: client)
    usage = {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8}
    replies = iter([
        AIMessage("", tool_calls=[
            {"name": "search_knowledge", "id": "r1", "args": {"query": "PRIVATE_SEARCH"}},
            {"name": "submit_hs_dosage", "id": "w1", "args": {"reason": "PRIVATE_REASON"}},
        ], usage_metadata=usage),
        AIMessage("PRIVATE_ANSWER", usage_metadata=usage),
    ])

    class Chat:
        def __init__(self, **kwargs):
            pass

        async def ainvoke(self, messages):
            return next(replies)

    class Toolbox:
        tools = []
        read_only = {"search_knowledge": True, "submit_hs_dosage": False}

        async def call(self, name, args):
            if name == "submit_hs_dosage":
                raise RuntimeError("PRIVATE_TOOL_EXCEPTION")
            return "PRIVATE_TOOL_CONTENT", False

    async def approve(request):
        return {"approved": True, "comment": "PRIVATE_COMMENT"}

    monkeypatch.setattr(langchain_openai, "ChatOpenAI", Chat)
    chat = make_deepseek_chat(Settings(llm_api_key="test", llm_model="test-model"))
    assert await run_turn(build_graph(chat, Toolbox()), "thread", "PRIVATE_QUESTION", approve) == "PRIVATE_ANSWER"
    client.flush()

    spans = exporter.get_finished_spans()
    root = next(span for span in spans if span.name == "copilot.turn")
    assert root.parent is None
    assert all(span.parent.span_id == root.context.span_id for span in spans if span is not root)
    assert [span.name for span in spans].count("copilot.model") == 2
    assert {"copilot.approval", "copilot.search_knowledge", "copilot.submit_hs_dosage"} <= {s.name for s in spans}
    assert all("PRIVATE_" not in repr(span.attributes) and not span.events for span in spans)
    assert "RuntimeError" in repr(next(s.attributes for s in spans if s.name == "copilot.submit_hs_dosage"))
    assert any("test-model" in repr(span.attributes) for span in spans if span.name == "copilot.model")


@pytest.fixture
def anyio_backend():
    return "asyncio"
