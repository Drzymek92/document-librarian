"""Retrieval: BM25, dense vector, and their fusion.

Three ways to find a chunk, and one selector that picks between them:

  bm25    lexical — exact terms, identifiers, error codes, rare words
  vector  semantic — paraphrase, synonyms, "the thing about X" queries
  hybrid  both, fused with Reciprocal Rank Fusion
  auto    hybrid when the catalog has vectors, bm25 when it doesn't

Neither retriever dominates: BM25 wins on a literal token the embedding smooths
away, dense wins when the wording of the question shares no words with the answer.
Fusing them is what makes the failure modes stop overlapping.
"""
import argparse
import os
import sys

from scripts import db, tracing
from scripts.logger import get_logger
from scripts.vector_store import Filters, get_vector_store

logger = get_logger("query")

MODES = ("auto", "bm25", "vector", "hybrid")

# Reciprocal-rank-fusion constant from the original RRF paper (Cormack et al., 2009):
# large enough that the top few ranks don't swamp the sum. It is the equal-weight
# baseline that tuning is measured against, not the default any more.
RRF_K_PAPER = 60

# Hybrid defaults, TUNED by scripts/tune_fusion.py on the dev split of
# eval/questions.jsonl and checked once on the held-out test split
# (eval/tuning/fusion_report.md). Equal-weight k=60 was the worst setting in the
# grid on both splits: on paraphrased questions BM25 promotes chunks that merely
# share a word, and with equal weights those outrank the vector's correct top hit.
# A small k and a BM25 weight of 0.3 keep the vector order and let BM25 break ties
# (test MRR .851 vs .820 for k=60, equal weights; on par with vector-only .848).
# Tuned on a 5-document demo corpus with no identifier-heavy text, where BM25 is
# strongest: on such a corpus, re-run the tuner on your own labelled questions or
# raise HYBRID_BM25_WEIGHT.
DEFAULT_RRF_K = 1.0
DEFAULT_BM25_WEIGHT = 0.3


def fusion_params() -> tuple[float, float]:
    """(k, bm25 weight) for hybrid search: env HYBRID_RRF_K / HYBRID_BM25_WEIGHT,
    else the tuned defaults. The vector weight is fixed at 1; only the ratio matters."""
    # An empty value counts as unset, so compose can pass the variables through blank.
    k = float(os.environ.get("HYBRID_RRF_K") or DEFAULT_RRF_K)
    w = float(os.environ.get("HYBRID_BM25_WEIGHT") or DEFAULT_BM25_WEIGHT)
    if k <= 0 or w < 0:
        raise ValueError("HYBRID_RRF_K must be > 0 and HYBRID_BM25_WEIGHT >= 0")
    return k, w


class NoEmbeddingsError(RuntimeError):
    """Vector or hybrid search was asked of a catalog that has no vectors yet."""

# Every result row carries the same keys whichever retriever produced it, so RRF
# can fuse them and one formatter can render them.
_SELECT_COLS = (
    "d.doc_id, d.filename, d.source_type, d.source_uri, d.summary, "
    "c.chunk_id, c.locator, c.text"
)
_ROW_KEYS = ["doc_id", "filename", "source_type", "source_uri", "summary",
             "chunk_id", "locator", "text", "score"]


def _filter_sql(
    types: list[str] | None, tags: list[str] | None, source: str | None
) -> tuple[str, list]:
    """WHERE-clause fragment shared by both retrievers, so a filter can never apply
    to one half of a hybrid search and not the other."""
    sql = ""
    params: list = []
    if types:
        sql += f" AND d.source_type IN ({','.join('?' for _ in types)})"
        params += types
    if source:
        sql += " AND d.source = ?"
        params.append(source)
    if tags:
        sql += (
            f" AND d.doc_id IN (SELECT doc_id FROM tags WHERE tag IN "
            f"({','.join('?' for _ in tags)}))"
        )
        params += tags
    return sql, params


def _bm25(
    con, query: str, limit: int,
    types: list[str] | None = None, tags: list[str] | None = None,
    source: str | None = None,
) -> list[dict]:
    fsql, fparams = _filter_sql(types, tags, source)
    sql = f"""
        SELECT {_SELECT_COLS}, s.score
        FROM (
            SELECT chunk_id, fts_main_chunks.match_bm25(chunk_id, ?) AS score
            FROM chunks
        ) s
        JOIN chunks c USING (chunk_id)
        JOIN documents d USING (doc_id)
        WHERE s.score IS NOT NULL{fsql}
        ORDER BY s.score DESC LIMIT ?
    """
    params = [query, *fparams, limit]
    with tracing.span("retrieve.bm25", kind="retriever", input=query, limit=limit) as s:
        rows = [dict(zip(_ROW_KEYS, row)) for row in con.execute(sql, params).fetchall()]
        tracing.set_output(s, tracing.hits_summary(rows))
    return rows


def _vector(
    con, query: str, limit: int,
    types: list[str] | None = None, tags: list[str] | None = None,
    source: str | None = None,
) -> list[dict]:
    from scripts import embed

    with tracing.span("retrieve.vector", kind="retriever", input=query, limit=limit) as s:
        store = get_vector_store(con)
        s.set_attribute(tracing.OBS_METADATA + "store", type(store).__name__)
        model = store.locked_model()
        if not model:
            raise NoEmbeddingsError(
                "This catalog has no embeddings yet. Run "
                "`python -m scripts.embed_backfill --db <catalog>` before using "
                "vector or hybrid search."
            )
        # The span sits here, around the call, rather than inside embed_query, so it
        # is the same span whichever embedder is plugged in.
        with tracing.span("embed.query", kind="embedding", input=query, model=model):
            qvec = embed.embed_query(query, model)
        rows = store.search(qvec, limit=limit,
                            filters=Filters(types=types, tags=tags, source=source))
        tracing.set_output(s, tracing.hits_summary(rows))
    return rows


def _rrf(bm25: list[dict], vector: list[dict], limit: int,
         params: tuple[float, float] | None = None) -> list[dict]:
    """Weighted Reciprocal Rank Fusion: score each chunk weight/(k + rank) in every
    list it appears in, and sum. `params` is (k, bm25 weight); default fusion_params().

    Fusing on RANK rather than on score is the whole point — a BM25 score and a
    cosine similarity live on different, unbounded, query-dependent scales, so any
    attempt to normalize them into one number needs a fudge factor that has to be
    re-tuned per corpus. Ranks need none, and a chunk both retrievers liked lands
    above one that only a single retriever ranked highly.
    """
    k, w_bm25 = params or fusion_params()
    with tracing.span("fuse.rrf", input={"bm25": len(bm25), "vector": len(vector)},
                      k=k, bm25_weight=w_bm25, limit=limit) as s:
        out = _fuse(bm25, vector, limit, k=k, weights=(w_bm25, 1.0))
        tracing.set_output(s, tracing.hits_summary(out))
    return out


def _fuse(bm25: list[dict], vector: list[dict], limit: int, k: float = RRF_K_PAPER,
          weights: tuple[float, float] = (1.0, 1.0)) -> list[dict]:
    """Weighted RRF: score = sum over lists of weight / (k + rank), rank from 1.
    `weights` is (bm25, vector); scripts.tune_fusion searches k and the weights."""
    fused: dict[str, dict] = {}
    for ranked, weight in zip((bm25, vector), weights):
        if not weight:
            continue
        for rank, row in enumerate(ranked, 1):
            entry = fused.setdefault(row["chunk_id"], {"row": row, "rrf": 0.0})
            entry["rrf"] += weight / (k + rank)
    out = []
    for entry in sorted(fused.values(), key=lambda e: e["rrf"], reverse=True):
        row = dict(entry["row"])
        row["score"] = entry["rrf"]
        out.append(row)
    return out[:limit]


def search(
    con,
    query: str,
    limit: int = 10,
    types: list[str] | None = None,
    tags: list[str] | None = None,
    source: str | None = None,
    mode: str = "auto",
) -> tuple[list[dict], str]:
    """Search the catalog. Returns (results, mode_used).

    `mode_used` is returned rather than assumed because `auto` resolves at call
    time: a caller (or an API response) needs to know which retriever actually ran.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode '{mode}'. Choose from {list(MODES)}.")
    with tracing.span("retrieve", kind="chain", input=query, mode=mode, limit=limit) as s:
        results, mode_used = _search(con, query, limit, types, tags, source, mode)
        s.set_attribute(tracing.OBS_METADATA + "mode_used", mode_used)
        tracing.set_output(s, tracing.hits_summary(results))
    return results, mode_used


def _search(
    con, query: str, limit: int, types: list[str] | None, tags: list[str] | None,
    source: str | None, mode: str,
) -> tuple[list[dict], str]:
    filt = dict(types=types, tags=tags, source=source)

    if mode == "auto":
        # Ask the configured store, not the catalog table: with a managed store the
        # vectors (and the model lock) live outside DuckDB.
        mode = "hybrid" if get_vector_store(con).locked_model() else "bm25"

    if mode == "bm25":
        return _bm25(con, query, limit, **filt), "bm25"
    if mode == "vector":
        return _vector(con, query, limit, **filt), "vector"

    # Fuse deeper lists than the caller asked for: a chunk ranked 8th by one
    # retriever and 30th by the other should still be able to surface, which it
    # cannot if each list is truncated at `limit` before fusion.
    pool = max(limit * 4, 20)
    return _rrf(_bm25(con, query, pool, **filt),
                _vector(con, query, pool, **filt), limit), "hybrid"


def format_results(
    results: list[dict], mode: str | None = None, snippet_chars: int = 240
) -> str:
    if not results:
        return "No matches."
    lines = [f"(mode: {mode})"] if mode else []
    for i, r in enumerate(results, 1):
        snippet = " ".join(r["text"].split())[:snippet_chars]
        lines.append(
            f"{i}. [{r['score']:.4f}] {r['filename']} ({r['source_type']}, {r['locator']})\n"
            f"   uri: {r['source_uri']}\n"
            f"   {snippet}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the librarian catalog.")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--db", default="catalog/librarian.duckdb", help="Catalog DB path")
    parser.add_argument("--type", dest="types", action="append", help="Filter by source_type (repeatable)")
    parser.add_argument("--tag", dest="tags", action="append", help="Filter by tag (repeatable)")
    parser.add_argument("--source", choices=["local", "gdrive"], default=None)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument(
        "--mode", choices=list(MODES), default="auto",
        help="Retrieval mode (default auto: hybrid if the catalog has embeddings, else bm25)",
    )
    args = parser.parse_args()

    try:
        con = db.connect(args.db)
        results, mode = search(
            con, args.query, limit=args.limit, types=args.types,
            tags=args.tags, source=args.source, mode=args.mode,
        )
        print(format_results(results, mode))
    except Exception:
        logger.exception("Query failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
