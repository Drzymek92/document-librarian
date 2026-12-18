"""HTTP service over one catalog: /search, /answer, /health.

    uvicorn scripts.api:app --host 127.0.0.1 --port 8000

Configuration is environment-only (no secrets in code or image):

  LIBRARIAN_DB    catalog path (default catalog/librarian.duckdb)
  VECTOR_STORE    duckdb (default) | pgvector  — see scripts/vector_store.py
  PGVECTOR_DSN    libpq DSN when VECTOR_STORE=pgvector; password via PGPASSWORD
  LLM_BASE_URL / LLM_API_KEY / LLM_MODEL   the OpenAI-compatible gateway that
                  embeds queries and generates /answer text
  LIBRARIAN_TRACING  unset (default) = no tracing; `otlp` = OpenTelemetry spans for
                  every request, retriever, embedding and generation call, exported
                  over OTLP/HTTP — see scripts/tracing.py

The catalog is opened READ-ONLY: the service never writes, so it can share the
file with other readers, and ingest/backfill run as separate processes. Each
request works on its own cursor of that one connection, which is how DuckDB wants
a connection shared across threads.
"""
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from scripts import answer as answer_mod
from scripts import db, query, tracing
from scripts.logger import get_logger
from scripts.vector_store import get_vector_store

logger = get_logger("api")

Mode = Literal["auto", "bm25", "vector", "hybrid"]
Source = Literal["local", "gdrive"]


class Hit(BaseModel):
    rank: int
    score: float
    doc_id: str
    filename: str
    source_type: str | None
    source_uri: str | None
    chunk_id: str
    locator: str | None
    text: str


class SearchResponse(BaseModel):
    query: str
    mode: str = Field(description="The retriever that actually ran (auto resolves at call time)")
    hits: list[Hit]


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Mode = "auto"
    limit: int = Field(default=5, ge=1, le=20)
    types: list[str] | None = None
    tags: list[str] | None = None
    source: Source | None = None


class Citation(BaseModel):
    n: int
    chunk_id: str
    doc_id: str
    filename: str
    locator: str | None
    source_uri: str | None


class AnswerResponse(BaseModel):
    answer: str
    mode: str
    citations: list[Citation]
    passages: int = Field(description="How many retrieved passages the model was shown")
    retried: bool = Field(False, description="The first reply was only a citation marker "
                                            "and was regenerated once")


def create_app(db_path: str | None = None) -> FastAPI:
    path = db_path or os.environ.get("LIBRARIAN_DB", "catalog/librarian.duckdb")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info(f"Opening catalog read-only: {path}")
        app.state.con = db.connect(path, read_only=True)
        tracing.init_from_env()  # no-op (and no OpenTelemetry import) unless LIBRARIAN_TRACING is set
        try:
            yield
        finally:
            app.state.con.close()
            tracing.flush()  # send the last batch of spans before the process exits

    app = FastAPI(
        title="Document Librarian",
        description="Hybrid (BM25 + dense, RRF-fused) search and cited answers over a document catalog.",
        version="0.2.0",
        lifespan=lifespan,
    )

    def cursor(request: Request):
        return request.app.state.con.cursor()

    @app.get("/health")
    def health(request: Request) -> dict:
        """Liveness AND readiness: the catalog answers a query and the configured
        vector store is reachable. A 503 here is what a compose/Container Apps
        health probe should act on."""
        con = cursor(request)
        try:
            docs, chunks = con.execute(
                "SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM chunks)"
            ).fetchone()
            store = get_vector_store(con)
            return {
                "status": "ok",
                "catalog": {"documents": docs, "chunks": chunks},
                "vector_store": {
                    "backend": type(store).__name__,
                    "embedding_model": store.locked_model(),
                    "vectors": store.count(),
                },
            }
        except Exception as exc:
            logger.exception("Health check failed")
            raise HTTPException(status_code=503, detail=f"unhealthy: {type(exc).__name__}")
        finally:
            con.close()

    @app.get("/search", response_model=SearchResponse)
    def search(
        request: Request,
        q: str = Query(min_length=1, max_length=2000, description="Search text"),
        mode: Mode = "auto",
        limit: int = Query(default=10, ge=1, le=50),
        type: list[str] | None = Query(default=None, description="Filter by source_type (repeatable)"),
        tag: list[str] | None = Query(default=None, description="Filter by tag (repeatable)"),
        source: Source | None = None,
    ) -> SearchResponse:
        con = cursor(request)
        with tracing.span("GET /search", trace_name="search",
                          input={"q": q, "mode": mode, "limit": limit}) as s:
            try:
                results, mode_used = query.search(
                    con, q, limit=limit, types=type, tags=tag, source=source, mode=mode
                )
            except query.NoEmbeddingsError as exc:
                raise HTTPException(status_code=409, detail=str(exc))
            except Exception:
                logger.exception("Search failed")
                raise HTTPException(status_code=502, detail="retrieval backend failed")
            finally:
                con.close()
            hits = [
                Hit(rank=i, **{k: r[k] for k in Hit.model_fields if k != "rank"})
                for i, r in enumerate(results, 1)
            ]
            tracing.set_output(s, {"mode": mode_used, "hits": tracing.hits_summary(results)},
                               trace=True)
        return SearchResponse(query=q, mode=mode_used, hits=hits)

    @app.post("/answer", response_model=AnswerResponse)
    def answer(request: Request, body: AnswerRequest) -> AnswerResponse:
        con = cursor(request)
        with tracing.span("POST /answer", trace_name="answer",
                          input={"question": body.question, "mode": body.mode,
                                 "limit": body.limit}) as s:
            try:
                out = answer_mod.answer(
                    con, body.question, limit=body.limit, mode=body.mode,
                    types=body.types, tags=body.tags, source=body.source,
                )
            except query.NoEmbeddingsError as exc:
                raise HTTPException(status_code=409, detail=str(exc))
            except Exception:
                logger.exception("Answer failed")
                raise HTTPException(status_code=502,
                                    detail="retrieval or generation backend failed")
            finally:
                con.close()
            tracing.set_output(s, {"answer": out["answer"],
                                   "citations": [c["chunk_id"] for c in out["citations"]]},
                               trace=True)
        return AnswerResponse(**out)

    return app


app = create_app()
