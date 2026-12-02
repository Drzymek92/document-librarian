"""One behavioural contract, run against every VectorStore backend.

The DuckDB cases always run. The pgvector cases need a PostgreSQL with the
`vector` extension available and are skipped unless PGVECTOR_TEST_DSN points at
one (CI provides a pgvector service container; locally `docker compose up -d
pgvector` and export the DSN + PGPASSWORD). Each pgvector test uses its own table,
dropped afterwards, so the cases never see each other's vectors.
"""
import os
import uuid

import pytest

from scripts import db, embed_backfill, query
from scripts.vector_store import (
    DuckDBVectorStore, Filters, PgVectorStore, get_vector_store,
)

PG_DSN = os.environ.get("PGVECTOR_TEST_DSN")


def _catalog(tmp_path):
    con = db.connect(str(tmp_path / "contract.duckdb"))
    db.init_schema(con)
    docs = [
        ("d1", "a.txt", "txt", ["animals"], "the quick brown fox jumps", "line 1"),
        ("d2", "b.pdf", "pdf", ["finance"], "invoice totals and payment terms", "page 1"),
        ("d3", "c.pdf", "pdf", ["animals"], "a lazy dog and a brown fox sleep", "page 2"),
    ]
    for doc_id, name, stype, tags, text, loc in docs:
        db.upsert_document(con, {"doc_id": doc_id, "path": f"/tmp/{name}", "filename": name,
                                 "source_type": stype, "source": "local",
                                 "source_uri": f"/tmp/{name}"})
        db.replace_chunks(con, doc_id, [{"ordinal": 0, "text": text, "locator": loc}])
        db.set_tags(con, doc_id, tags)
    db.rebuild_fts_index(con)
    return con


@pytest.fixture(params=["duckdb", "pgvector"])
def make_store(request, tmp_path):
    """Returns (con, store) for the parametrised backend."""
    con = _catalog(tmp_path)
    if request.param == "duckdb":
        yield con, DuckDBVectorStore(con)
        return
    if not PG_DSN:
        pytest.skip("PGVECTOR_TEST_DSN not set")
    table = f"t_{uuid.uuid4().hex[:12]}"
    store = PgVectorStore(con, PG_DSN, table=table)
    yield con, store
    store.pg.execute(f"DROP TABLE IF EXISTS {table}")
    store.pg.execute(f"DROP TABLE IF EXISTS {table}_meta")


def test_model_lock_holds_first_choice(make_store):
    _, store = make_store
    assert store.locked_model() is None
    assert store.ensure_model("model-a") == "model-a"
    assert store.ensure_model("model-b") == "model-a"
    assert store.locked_model() == "model-a"


def test_upsert_missing_and_count(make_store, toy_embedder):
    _, store = make_store
    pending = store.missing_chunks()
    assert len(pending) == 3
    assert store.upsert([(cid, toy_embedder(t)) for cid, t in pending]) == 3
    assert store.missing_chunks() == []
    assert store.count() == 3
    # Re-upserting the same chunk replaces its vector rather than duplicating it.
    cid, text = pending[0]
    assert store.upsert([(cid, toy_embedder(text + " again"))]) == 1
    assert store.count() == 3


def test_search_ranks_and_returns_locators(make_store, toy_embedder):
    _, store = make_store
    store.upsert([(cid, toy_embedder(t)) for cid, t in store.missing_chunks()])
    hits = store.search(toy_embedder("brown fox"), limit=3)
    assert [h["doc_id"] for h in hits][:2] in (["d1", "d3"], ["d3", "d1"])
    assert hits[0]["score"] >= hits[-1]["score"]
    assert all(h["locator"] and h["text"] and h["filename"] for h in hits)


def test_search_filters(make_store, toy_embedder):
    _, store = make_store
    store.upsert([(cid, toy_embedder(t)) for cid, t in store.missing_chunks()])
    qv = toy_embedder("brown fox")
    assert {h["doc_id"] for h in store.search(qv, filters=Filters(types=["pdf"]))} == {"d2", "d3"}
    assert {h["doc_id"] for h in store.search(qv, filters=Filters(tags=["animals"]))} == {"d1", "d3"}
    assert store.search(qv, filters=Filters(tags=["no-such-tag"])) == []
    assert store.search(qv, filters=Filters(source="gdrive")) == []


def test_reingest_leaves_no_stale_vector(make_store, toy_embedder):
    """Re-ingesting a document replaces its chunks; its old vector must neither be
    returned by search nor survive the next backfill."""
    con, store = make_store
    store.upsert([(cid, toy_embedder(t)) for cid, t in store.missing_chunks()])
    db.replace_chunks(con, "d1", [{"ordinal": 0, "text": "rewritten about whales", "locator": "line 1"},
                                  {"ordinal": 1, "text": "and more whales", "locator": "line 2"}])
    # d1-00000 kept its id but not its text: its old vector must not be served.
    hits = store.search(toy_embedder("quick brown fox jumps"), limit=10)
    assert all(h["doc_id"] != "d1" for h in hits)
    store.prune_orphans()
    assert [cid for cid, _ in store.missing_chunks()] == ["d1-00000", "d1-00001"]
    store.upsert([(cid, toy_embedder(t)) for cid, t in store.missing_chunks()])
    assert store.count() == 4


def test_hybrid_search_runs_through_the_configured_store(make_store, toy_embedder, monkeypatch):
    """The query layer reaches the backend only through get_vector_store()."""
    con, store = make_store
    monkeypatch.setattr("scripts.query.get_vector_store", lambda c: store)
    monkeypatch.setattr("scripts.embed_backfill.get_vector_store", lambda c: store)
    assert embed_backfill.backfill(con, model="toy-model") == 3
    results, mode = query.search(con, "brown fox", mode="auto", limit=3)
    assert mode == "hybrid"
    assert {r["doc_id"] for r in results[:2]} == {"d1", "d3"}


# --- factory / config ---------------------------------------------------------


def test_factory_defaults_to_duckdb(tmp_path, monkeypatch):
    monkeypatch.delenv("VECTOR_STORE", raising=False)
    assert isinstance(get_vector_store(_catalog(tmp_path)), DuckDBVectorStore)


def test_factory_pgvector_requires_a_dsn(tmp_path, monkeypatch):
    monkeypatch.setenv("VECTOR_STORE", "pgvector")
    monkeypatch.delenv("PGVECTOR_DSN", raising=False)
    with pytest.raises(RuntimeError, match="PGVECTOR_DSN"):
        get_vector_store(_catalog(tmp_path))


def test_factory_rejects_unknown_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("VECTOR_STORE", "faiss")
    with pytest.raises(ValueError, match="Unknown VECTOR_STORE"):
        get_vector_store(_catalog(tmp_path))


def test_pgvector_rejects_an_unsafe_table_name(tmp_path):
    with pytest.raises(ValueError, match="Invalid pgvector table"):
        PgVectorStore(_catalog(tmp_path), "host=unused", table="x; DROP TABLE y")
