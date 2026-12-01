"""HTTP contract for /health, /search and /answer (FastAPI TestClient, no network)."""
import pytest
from fastapi.testclient import TestClient

from scripts import api, db, embed_backfill, extractors, ingest


def _catalog(tmp_path, sample_dir, monkeypatch, embedded: bool = False) -> str:
    monkeypatch.setattr(extractors, "_default_vision_transcribe", lambda p, m: "Receipt 99.50")
    path = str(tmp_path / "api.duckdb")
    con = db.connect(path)
    db.init_schema(con)
    ingest.ingest_local_folder(con, sample_dir, effort="low")
    if embedded:
        embed_backfill.backfill(con, model="toy-model")
    con.close()  # the service opens it read-only; one process can't mix both modes
    return path


@pytest.fixture
def client(tmp_path, sample_dir, monkeypatch):
    monkeypatch.delenv("VECTOR_STORE", raising=False)
    with TestClient(api.create_app(_catalog(tmp_path, sample_dir, monkeypatch))) as c:
        yield c


@pytest.fixture
def embedded_client(tmp_path, sample_dir, monkeypatch, toy_embedder):
    monkeypatch.delenv("VECTOR_STORE", raising=False)
    path = _catalog(tmp_path, sample_dir, monkeypatch, embedded=True)
    with TestClient(api.create_app(path)) as c:
        yield c


def test_health_reports_catalog_and_store(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["catalog"]["documents"] > 0 and body["catalog"]["chunks"] > 0
    assert body["vector_store"] == {"backend": "DuckDBVectorStore",
                                    "embedding_model": None, "vectors": 0}


def test_search_returns_ranked_hits_with_locators(client):
    r = client.get("/search", params={"q": "quick brown fox", "limit": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "bm25"  # auto, and the catalog has no vectors
    hits = body["hits"]
    assert hits and [h["rank"] for h in hits] == list(range(1, len(hits) + 1))
    assert hits[0]["score"] >= hits[-1]["score"]
    assert all(h["locator"] and h["chunk_id"] and h["filename"] for h in hits)


def test_search_filters_by_type(client):
    r = client.get("/search", params=[("q", "fox"), ("type", "docx")])
    assert r.status_code == 200
    assert {h["source_type"] for h in r.json()["hits"]} == {"docx"}


def test_search_hybrid_once_embedded(embedded_client):
    r = embedded_client.get("/search", params={"q": "quick brown fox", "mode": "hybrid"})
    assert r.status_code == 200
    assert r.json()["mode"] == "hybrid" and r.json()["hits"]
    assert embedded_client.get("/health").json()["vector_store"]["embedding_model"] == "toy-model"


def test_vector_search_without_embeddings_is_409(client):
    r = client.get("/search", params={"q": "fox", "mode": "vector"})
    assert r.status_code == 409
    assert "no embeddings yet" in r.json()["detail"]


@pytest.mark.parametrize("params", [{"q": ""}, {"q": "fox", "mode": "semantic"},
                                    {"q": "fox", "limit": 0}])
def test_search_rejects_bad_input(client, params):
    assert client.get("/search", params=params).status_code == 422


def test_answer_cites_retrieved_chunks(client, monkeypatch):
    monkeypatch.setattr("scripts.llm_client.llm_call",
                        lambda prompt, system=None: "It is quick and brown [1].")
    r = client.post("/answer", json={"question": "quick brown fox", "limit": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "It is quick and brown [1]."
    assert body["passages"] >= 1
    assert body["citations"][0]["n"] == 1 and body["citations"][0]["chunk_id"]


def test_answer_generation_failure_is_502(client, monkeypatch):
    def down(*a, **k):
        raise ConnectionError("gateway down")
    monkeypatch.setattr("scripts.llm_client.llm_call", down)
    r = client.post("/answer", json={"question": "quick brown fox"})
    assert r.status_code == 502


def test_answer_rejects_empty_question(client):
    assert client.post("/answer", json={"question": ""}).status_code == 422
