"""One passing test per retrieval mode, plus the fusion rule itself."""
import pytest

from scripts import db, embed_backfill, extractors, ingest, query


def _ingested(tmp_path, sample_dir, monkeypatch):
    monkeypatch.setattr(
        extractors, "_default_vision_transcribe", lambda path, model: "Receipt 99.50"
    )
    con = db.connect(str(tmp_path / "c.duckdb"))
    db.init_schema(con)
    ingest.ingest_local_folder(con, sample_dir, effort="low")
    return con


def _embedded(tmp_path, sample_dir, monkeypatch):
    con = _ingested(tmp_path, sample_dir, monkeypatch)
    embed_backfill.backfill(con, model="toy-model")
    return con


# --- one test per mode ------------------------------------------------------


def test_mode_bm25(tmp_path, sample_dir, monkeypatch):
    results, mode = query.search(con := _ingested(tmp_path, sample_dir, monkeypatch),
                                 "fox", mode="bm25")
    assert mode == "bm25"
    assert results and results[0]["score"] >= results[-1]["score"]
    del con


def test_mode_vector(tmp_path, sample_dir, monkeypatch, toy_embedder):
    con = _embedded(tmp_path, sample_dir, monkeypatch)
    results, mode = query.search(con, "fox", mode="vector")
    assert mode == "vector"
    assert results and results[0]["score"] >= results[-1]["score"]
    # Cosine similarity is bounded, unlike BM25 — a cheap check that the vector
    # path really ran rather than silently falling back to lexical scores.
    assert all(-1.0 <= r["score"] <= 1.0 for r in results)


def test_mode_hybrid(tmp_path, sample_dir, monkeypatch, toy_embedder):
    con = _embedded(tmp_path, sample_dir, monkeypatch)
    results, mode = query.search(con, "fox", mode="hybrid", limit=5)
    assert mode == "hybrid"
    assert results and len(results) <= 5
    assert results[0]["score"] >= results[-1]["score"]
    # Fused scores are weighted RRF sums, so they sit in (0, (w_bm25 + 1)/(k + 1)]
    # — never a raw BM25 score.
    k, w = query.fusion_params()
    assert all(0 < r["score"] <= (w + 1) / (k + 1) + 1e-12 for r in results)


def test_mode_auto_falls_back_to_bm25_without_vectors(tmp_path, sample_dir, monkeypatch):
    con = _ingested(tmp_path, sample_dir, monkeypatch)
    results, mode = query.search(con, "fox", mode="auto")
    assert mode == "bm25"
    assert results


def test_mode_auto_uses_hybrid_once_embedded(tmp_path, sample_dir, monkeypatch, toy_embedder):
    con = _embedded(tmp_path, sample_dir, monkeypatch)
    results, mode = query.search(con, "fox", mode="auto")
    assert mode == "hybrid"
    assert results


# --- selector edges ---------------------------------------------------------


def test_vector_mode_without_embeddings_is_a_clear_error(tmp_path, sample_dir, monkeypatch):
    con = _ingested(tmp_path, sample_dir, monkeypatch)
    with pytest.raises(RuntimeError, match="no embeddings yet"):
        query.search(con, "fox", mode="vector")


def test_unknown_mode_rejected(tmp_path, sample_dir, monkeypatch):
    con = _ingested(tmp_path, sample_dir, monkeypatch)
    with pytest.raises(ValueError, match="Unknown mode"):
        query.search(con, "fox", mode="semantic")


def test_hybrid_applies_filters_to_both_retrievers(tmp_path, sample_dir, monkeypatch, toy_embedder):
    con = _embedded(tmp_path, sample_dir, monkeypatch)
    results, _ = query.search(con, "fox", mode="hybrid", types=["docx"], limit=20)
    assert results
    assert all(r["source_type"] == "docx" for r in results)


# --- the fusion rule itself -------------------------------------------------


def test_rrf_rewards_agreement_over_a_single_strong_rank():
    """A chunk ranked 2nd by both retrievers must beat one ranked 1st by only one:
    that trade is the entire reason to fuse rather than to pick a winner."""
    bm25 = [{"chunk_id": "solo", "text": "x", "score": 99.0},
            {"chunk_id": "both", "text": "y", "score": 98.0}]
    vector = [{"chunk_id": "other", "text": "z", "score": 0.9},
              {"chunk_id": "both", "text": "y", "score": 0.8}]

    fused = query._rrf(bm25, vector, limit=10, params=(query.RRF_K_PAPER, 1.0))
    assert fused[0]["chunk_id"] == "both"
    # Rank 2 in each list (ranks start at 1), so the score is 2/(60+2).
    assert fused[0]["score"] == pytest.approx(2 / (query.RRF_K_PAPER + 2))
    assert fused[1]["score"] == pytest.approx(1 / (query.RRF_K_PAPER + 1))


def test_tuned_default_lets_the_vector_top_hit_win_and_bm25_break_ties():
    """The tuned default (k=1, BM25 weight .3) trades agreement for the vector order:
    a vector rank-1 chunk beats one both retrievers ranked 2nd, while BM25's top hit
    can still lift a chunk one place below the vector's first."""
    assert query.fusion_params() == (query.DEFAULT_RRF_K, query.DEFAULT_BM25_WEIGHT)
    bm25 = [{"chunk_id": "solo", "score": 9.0}, {"chunk_id": "both", "score": 8.0}]
    vector = [{"chunk_id": "other", "score": 0.9}, {"chunk_id": "both", "score": 0.8}]
    assert [r["chunk_id"] for r in query._rrf(bm25, vector, limit=10)][:2] == ["other", "both"]
    vector = [{"chunk_id": c, "score": 0.9} for c in ("a", "b", "c")]
    order = [r["chunk_id"] for r in query._rrf([{"chunk_id": "c", "score": 1.0}], vector, 10)]
    assert order == ["a", "c", "b"]


def test_fusion_params_read_the_environment(monkeypatch):
    monkeypatch.setenv("HYBRID_RRF_K", "60")
    monkeypatch.setenv("HYBRID_BM25_WEIGHT", "1")
    assert query.fusion_params() == (60.0, 1.0)
    monkeypatch.setenv("HYBRID_RRF_K", "")
    monkeypatch.setenv("HYBRID_BM25_WEIGHT", "")
    assert query.fusion_params() == (query.DEFAULT_RRF_K, query.DEFAULT_BM25_WEIGHT)
    monkeypatch.setenv("HYBRID_RRF_K", "0")
    with pytest.raises(ValueError):
        query.fusion_params()


def test_zero_bm25_weight_is_vector_order():
    bm25 = [{"chunk_id": "x", "score": 9.0}]
    vector = [{"chunk_id": "a", "score": 0.9}, {"chunk_id": "b", "score": 0.8}]
    assert [r["chunk_id"] for r in query._rrf(bm25, vector, 10, params=(60, 0.0))] == ["a", "b"]


def test_rrf_deduplicates_chunks_seen_twice():
    row = {"chunk_id": "c1", "text": "t", "score": 1.0}
    fused = query._rrf([dict(row)], [dict(row)], limit=10)
    assert len(fused) == 1
