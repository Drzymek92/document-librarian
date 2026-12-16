"""Tracing: the span tree /search and /answer emit (in-memory exporter, no network, no
Langfuse), and the guarantee that tracing switched off imports no OpenTelemetry at all."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from scripts import api, db, embed_backfill, extractors, ingest, llm_client, query, tracing

ROOT = Path(__file__).resolve().parents[1]


def _catalog(tmp_path, sample_dir, monkeypatch, embedded: bool) -> str:
    monkeypatch.setattr(extractors, "_default_vision_transcribe", lambda p, m: "Receipt 99.50")
    path = str(tmp_path / "trace.duckdb")
    con = db.connect(path)
    db.init_schema(con)
    ingest.ingest_local_folder(con, sample_dir, effort="low")
    if embedded:
        embed_backfill.backfill(con, model="toy-model")
    con.close()
    return path


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    tracing.configure(exporter, batch=False)
    yield exporter
    tracing.shutdown()


@pytest.fixture
def client(tmp_path, sample_dir, monkeypatch, toy_embedder):
    monkeypatch.delenv("VECTOR_STORE", raising=False)
    monkeypatch.delenv(tracing.ENV_SWITCH, raising=False)
    path = _catalog(tmp_path, sample_dir, monkeypatch, embedded=True)
    with TestClient(api.create_app(path)) as c:
        yield c


def _tree(exporter) -> tuple[dict, dict]:
    """(name -> span, name -> parent name). Names are unique within one request."""
    finished = exporter.get_finished_spans()
    by_id = {s.context.span_id: s for s in finished}
    names = [s.name for s in finished]
    assert len(names) == len(set(names)), names
    by_name = {s.name: s for s in finished}
    parent = {s.name: (by_id[s.parent.span_id].name if s.parent else None) for s in finished}
    assert len({s.context.trace_id for s in finished}) == 1, "one request, one trace"
    return by_name, parent


def _attr(span, key):
    return span.attributes.get(key)


def test_hybrid_search_emits_one_span_per_retriever_plus_fusion(client, spans):
    r = client.get("/search", params={"q": "quick brown fox", "mode": "hybrid", "limit": 3})
    assert r.status_code == 200
    s, parent = _tree(spans)
    assert parent == {
        "GET /search": None,
        "retrieve": "GET /search",
        "retrieve.bm25": "retrieve",
        "retrieve.vector": "retrieve",
        "embed.query": "retrieve.vector",
        "fuse.rrf": "retrieve",
    }
    root = s["GET /search"]
    assert _attr(root, tracing.TRACE_NAME) == "search"
    assert json.loads(_attr(root, tracing.TRACE_INPUT))["q"] == "quick brown fox"
    out = json.loads(_attr(root, tracing.TRACE_OUTPUT))
    assert out["mode"] == "hybrid"
    assert [h["chunk_id"] for h in out["hits"]] == [h["chunk_id"] for h in r.json()["hits"]]

    assert _attr(s["retrieve.bm25"], tracing.OBS_TYPE) == "retriever"
    assert _attr(s["retrieve.vector"], tracing.OBS_TYPE) == "retriever"
    assert _attr(s["retrieve.vector"], tracing.OBS_METADATA + "store") == "DuckDBVectorStore"
    emb = s["embed.query"]
    assert _attr(emb, tracing.OBS_TYPE) == "embedding"
    assert _attr(emb, tracing.OBS_MODEL) == "toy-model"
    assert _attr(emb, tracing.OBS_INPUT) == "quick brown fox"
    fuse = s["fuse.rrf"]
    assert _attr(fuse, tracing.OBS_METADATA + "k") == query.DEFAULT_RRF_K
    assert _attr(fuse, tracing.OBS_METADATA + "bm25_weight") == query.DEFAULT_BM25_WEIGHT
    # Fusion's output is exactly what the endpoint returned, in the same order.
    assert [h["chunk_id"] for h in json.loads(_attr(fuse, tracing.OBS_OUTPUT))] == \
        [h["chunk_id"] for h in r.json()["hits"]]
    assert _attr(s["retrieve"], tracing.OBS_METADATA + "mode_used") == "hybrid"


def test_bm25_search_has_no_vector_or_fusion_spans(client, spans):
    assert client.get("/search", params={"q": "fox", "mode": "bm25"}).status_code == 200
    _, parent = _tree(spans)
    assert set(parent) == {"GET /search", "retrieve", "retrieve.bm25"}


class _FakeChat:
    """Stands in for ChatOpenAI: answers like an OpenAI-compatible endpoint would,
    usage and served model included, so llm_call's real code path runs."""
    model_name = "llama3.2:3b"

    def invoke(self, messages):
        return AIMessage(
            content="It is quick and brown [1].",
            usage_metadata={"input_tokens": 321, "output_tokens": 9, "total_tokens": 330},
            response_metadata={"model_name": "llama3.2:3b"},
        )


def test_answer_traces_retrieval_and_the_generation_with_model_and_usage(client, spans, monkeypatch):
    monkeypatch.setattr(llm_client, "get_llm", lambda **kw: _FakeChat())
    r = client.post("/answer", json={"question": "quick brown fox", "mode": "hybrid", "limit": 3})
    assert r.status_code == 200
    s, parent = _tree(spans)
    assert parent["retrieve"] == "POST /answer"
    assert parent["generate"] == "POST /answer"
    assert {"retrieve.bm25", "retrieve.vector", "embed.query", "fuse.rrf"} <= set(parent)

    root = s["POST /answer"]
    assert _attr(root, tracing.TRACE_NAME) == "answer"
    assert json.loads(_attr(root, tracing.TRACE_OUTPUT))["answer"] == "It is quick and brown [1]."

    gen = s["generate"]
    assert _attr(gen, tracing.OBS_TYPE) == "generation"
    assert _attr(gen, tracing.OBS_MODEL) == "llama3.2:3b"
    assert _attr(gen, tracing.GENAI_REQUEST_MODEL) == "llama3.2:3b"
    assert json.loads(_attr(gen, tracing.OBS_USAGE)) == {"input": 321, "output": 9, "total": 330}
    assert _attr(gen, tracing.GENAI_INPUT_TOKENS) == 321
    assert _attr(gen, tracing.GENAI_OUTPUT_TOKENS) == 9
    assert json.loads(_attr(gen, tracing.OBS_MODEL_PARAMS)) == {"temperature": 0.0}
    messages = json.loads(_attr(gen, tracing.OBS_INPUT))
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[1]["content"].endswith("Question: quick brown fox")
    assert _attr(gen, tracing.OBS_OUTPUT) == "It is quick and brown [1]."


def test_a_failed_generation_is_an_error_observation(client, spans, monkeypatch):
    def down(*a, **k):
        raise ConnectionError("gateway down")
    monkeypatch.setattr("scripts.llm_client.llm_call", down)
    assert client.post("/answer", json={"question": "quick brown fox"}).status_code == 502
    s, _ = _tree(spans)
    assert _attr(s["generate"], tracing.OBS_LEVEL) == "ERROR"
    assert "gateway down" in _attr(s["generate"], tracing.OBS_STATUS)
    assert not s["generate"].status.is_ok


def test_langfuse_target_is_the_otel_endpoint_with_basic_auth(monkeypatch):
    monkeypatch.setenv("LANGFUSE_HOST", "http://langfuse-web:3000/")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    endpoint, headers = tracing._otlp_target()
    assert endpoint == "http://langfuse-web:3000/api/public/otel/v1/traces"
    assert headers == {"Authorization": "Basic cGstbGYtdGVzdDpzay1sZi10ZXN0"}  # b64 of pk:sk


def test_langfuse_host_without_keys_fails_loudly(monkeypatch):
    monkeypatch.setenv("LANGFUSE_HOST", "http://langfuse-web:3000")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    with pytest.raises(RuntimeError, match="LANGFUSE_PUBLIC_KEY"):
        tracing._otlp_target()


def test_unknown_switch_value_is_rejected(monkeypatch):
    monkeypatch.setenv(tracing.ENV_SWITCH, "langfsue")
    with pytest.raises(ValueError, match="otlp"):
        tracing.init_from_env()
    assert not tracing.enabled()


def _run_fresh(*parts: str) -> None:
    """Run the code `parts` (each dedented on its own) in a new interpreter with every
    tracing variable removed."""
    script = "\n".join(textwrap.dedent(p) for p in parts)
    env = {k: v for k, v in os.environ.items()
           if k not in (tracing.ENV_SWITCH, "VECTOR_STORE")
           and not k.startswith(("LANGFUSE_", "OTEL_"))}
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip().endswith("ok")


_SERVE_SEARCH_AND_ANSWER = """
    from fastapi.testclient import TestClient
    from scripts import api, tracing
    with TestClient(api.create_app({path!r})) as c:
        assert c.get("/search", params={{"q": "quick brown fox"}}).status_code == 200
        assert c.post("/answer", json={{"question": "quick brown fox"}}).status_code == 200
    assert not tracing.enabled()
    otel = sorted(m for m in sys.modules if m.split(".")[0] == "opentelemetry")
"""


def test_tracing_off_imports_no_opentelemetry(tmp_path, sample_dir, monkeypatch):
    """Off is off: a fresh interpreter serves /search and /answer with the switch unset,
    and the service's own code never loads an opentelemetry module (the packages are
    installed, so this is a real check). The chat client is stubbed out of the process
    so langchain/langsmith — which probe for OpenTelemetry on their own, see below —
    are not in it either."""
    path = _catalog(tmp_path, sample_dir, monkeypatch, embedded=False)
    _run_fresh("""
        import sys, types
        stub = types.ModuleType("scripts.llm_client")
        stub.llm_call = lambda prompt, system=None: "quick [1]"
        sys.modules["scripts.llm_client"] = stub
    """, _SERVE_SEARCH_AND_ANSWER.format(path=path), """
    assert "langsmith" not in sys.modules
    assert not otel, otel
    print("ok")
    """)


def test_tracing_off_with_langchain_loaded_configures_and_exports_nothing(
        tmp_path, sample_dir, monkeypatch):
    """With the real chat client imported, langsmith (a langchain dependency) does its
    own `try: from opentelemetry.sdk.trace import TracerProvider` whenever the package
    is installed. That import is theirs, not ours, and inert: with tracing off no
    exporter is loaded and the global tracer provider is never set."""
    path = _catalog(tmp_path, sample_dir, monkeypatch, embedded=False)
    _run_fresh("""
        import sys
        import scripts.llm_client
        scripts.llm_client.llm_call = lambda prompt, system=None: "quick [1]"
    """, _SERVE_SEARCH_AND_ANSWER.format(path=path), """
    assert not [m for m in otel if m.startswith("opentelemetry.exporter")], otel
    if "opentelemetry.trace" in sys.modules:
        from opentelemetry import trace
        assert type(trace.get_tracer_provider()).__name__ == "ProxyTracerProvider"
    print("ok")
    """)
