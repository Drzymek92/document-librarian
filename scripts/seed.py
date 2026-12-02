"""One-shot catalog bootstrap: (pull the embedding model,) ingest a folder, embed it.

This is the `seed` service in compose.yaml — it runs to completion before the API
starts. Every step is idempotent, so re-running it on an unchanged corpus is a
no-op: unchanged files are skipped by ingest and the backfill only embeds chunks
that have no vector yet.

    python -m scripts.seed --corpus demo/corpus --db catalog/librarian.duckdb \
        --embed-model nomic-embed-text --ollama-url http://localhost:11434
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

from scripts import db, embed_backfill, ingest
from scripts.logger import get_logger
from scripts.vector_store import get_vector_store

logger = get_logger("seed")


def pull_ollama_model(base_url: str, model: str, timeout: float = 900.0) -> None:
    """Ask an Ollama server to download `model` (a no-op if it already has it)."""
    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/pull",
        data=json.dumps({"model": model, "stream": False}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = json.loads(resp.read() or b"{}").get("status")
    if status != "success":
        raise RuntimeError(f"Ollama pull of {model} did not succeed (status={status!r})")
    logger.info(f"Ollama has {model}")


def seed(db_path: str, corpus: str, embed_model: str | None,
         ollama_url: str | None = None) -> dict:
    if ollama_url and embed_model:
        pull_ollama_model(ollama_url, embed_model)
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = db.connect(db_path)
    try:
        db.init_schema(con)
        # No enrichment: the demo corpus is plain text, and seeding must not need a
        # chat model — only the embedding model.
        ingest.ingest_local_folder(con, corpus, effort="low", do_enrich=False)
        embedded = embed_backfill.backfill(con, model=embed_model) if embed_model else 0
        docs = con.execute("SELECT count(*) FROM documents").fetchone()[0]
        vectors = get_vector_store(con).count() if embed_model else 0
    finally:
        con.close()
    summary = {"documents": docs, "embedded_now": embedded, "vectors": vectors}
    logger.info(f"Seed complete: {summary}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest and embed a folder into a catalog.")
    parser.add_argument("--corpus", required=True, help="Folder of documents to ingest")
    parser.add_argument("--db", default="catalog/librarian.duckdb", help="Catalog DB path")
    parser.add_argument("--embed-model", default=None,
                        help="Embedding model; omit to build a BM25-only catalog")
    parser.add_argument("--ollama-url", default=None,
                        help="Ollama server to pull --embed-model into first (optional)")
    args = parser.parse_args()
    try:
        print(json.dumps(seed(args.db, args.corpus, args.embed_model, args.ollama_url)))
    except Exception:
        logger.exception("Seed failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
