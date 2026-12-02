# Document Librarian

> Ingest a pile of mixed documents — PDFs, Word, Excel, CSV/TSV, JSON, HTML, Markdown, images — into one searchable catalog, then ask it questions and get back ranked, source-cited snippets.

![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://github.com/Drzymek92/document-librarian/actions/workflows/ci.yml/badge.svg)

## Overview

Document Librarian turns a heterogeneous folder of files (local or Google Drive) into a single
**DuckDB** catalog with full-text search. Each file is extracted into text chunks tagged with a
precise locator (page, sheet, row range, heading), enriched with metadata, and indexed for
**hybrid retrieval** — BM25 keyword search and dense-vector semantic search, fused with Reciprocal
Rank Fusion. Instead of re-reading raw files, any downstream tool or person can ask
*"what do I know about X?"* and get back the most relevant passages with their source and location.

It is built around a **cost-tiered effort model**: the economical tier spends zero LLM tokens
beyond unavoidable image OCR, while the high tier adds vision OCR for scanned pages plus
LLM-generated summaries and topical tags — so you trade cost for richness explicitly.

## Features

- **Eight file types, each handled on its own terms:**
  - **PDF** — per-page text; scanned/image-only pages fall back to vision OCR (high tier).
  - **DOCX** — paragraphs *and* table cells, walked in document order.
  - **XLSX** — per-sheet rows, header repeated per chunk, sheet-named locators.
  - **CSV / TSV** — delimiter and encoding auto-sniffed (`,`/`;`/tab, UTF-8→CP1252 fallback) so locale exports don't collapse into one column.
  - **JSON / JSONL** — nested records flattened to searchable `a.b[0].c: value` lines.
  - **HTML** — scripts/styles stripped, `<title>` captured.
  - **Markdown** — split by headings, with each heading used as the chunk locator.
  - **Images** — transcribed and described by a vision model.
- **Hybrid retrieval with a mode selector** — `bm25` (lexical), `vector` (dense embeddings,
  exact cosine), `hybrid` (both, fused by Reciprocal Rank Fusion at k=60), or `auto`, which
  picks hybrid when the catalog has embeddings and BM25 when it does not. Filters by file type,
  tag, and source apply to every mode.
- **Idempotent ingestion** — documents are keyed by a hash of identity + modified time, so
  re-scanning a large folder skips unchanged files.
- **Local *and* Google Drive sources** — native Google files are exported (Doc→docx, Sheet→xlsx,
  Slides→pdf) before extraction. *(Optional; see Google Drive support below.)*
- **Two effort tiers** trading token cost for enrichment depth.
- **HTTP service** (FastAPI) — `/search`, `/answer` (retrieval-augmented answers that cite the
  chunks they used, by locator), and `/health`.
- **Swappable vector store** — exact DuckDB cosine by default, or **PostgreSQL + pgvector** (HNSW
  index) chosen by one environment variable; both pass the same behavioural contract tests.
- **One-command stack** — `docker compose up` brings up the service, pgvector and a CPU-only
  Ollama, seeds a demo corpus and embeds it; CI does exactly that and runs a real `/search`.
- **Opt-in tracing** — OpenTelemetry spans for every request, retriever, query embedding, the
  fusion step and the answer generation (model, token usage), exported over OTLP/HTTP to a
  self-hosted Langfuse. Off by default, and off loads nothing.
- **111 tests** covering every extractor, the ingest pipeline, each retrieval mode, both vector
  stores, the HTTP API, the trace tree and the compose files.

## Demo

### How it works

```mermaid
flowchart TD
    A([Start]) --> B{Source?}
    B -- Local folder --> C[Walk folder for supported files]
    B -- Google Drive --> D[Authenticate, list folder recursively]
    D --> E{Changed since last scan?}
    E -- No --> F[Skip: unchanged]
    E -- Yes --> G{Supported type?}
    G -- No --> H[Skip: log unsupported]
    G -- Native Google --> I[Export: Doc to docx, Sheet to xlsx, Slides to pdf]
    G -- Binary --> J[Download as-is]
    C --> K[For each file]
    I --> K
    J --> K
    K --> L[Extract text into located chunks]
    L --> M{Effort tier?}
    M -- low --> N[Cheap keyword tags, no LLM]
    M -- high --> O[LLM summary and tags]
    N --> P[Upsert document and chunks]
    O --> P
    P --> Q[Rebuild full-text index]
    Q --> R([Catalog ready])
    R --> S{Retrieval mode}
    S -- bm25 --> U[BM25 keyword ranking]
    S -- vector --> V[Cosine over chunk embeddings]
    S -- hybrid --> U
    S -- hybrid --> V
    U --> W[Reciprocal Rank Fusion k=60]
    V --> W
    W --> T([Ranked results: file, locator, snippet])
```

### Sample run

```console
$ python -m scripts.ingest local ./docs --effort low
INFO | Ingested quarterly_report.pdf (8 chunks)
INFO | Ingested feedback_export.json (12 chunks)
INFO | Ingested locale_matrix.tsv (3 chunks)
INFO | Ingest complete: 14 documents, 96 chunks

$ python -m scripts.query "locale specific issues" --type xlsx --limit 3
1. [7.41] locale_matrix.xlsx (xlsx, sheet 'EU')
   uri: /docs/locale_matrix.xlsx
   region,locale,issue ... fr-CA,date format mismatch in export ...
2. [5.12] feedback_export.json (json, records 3-5)
   uri: /docs/feedback_export.json
   locale: es-CO  note.text: currency symbol rendered incorrectly ...
```

## Architecture / How it works

The pipeline is four modular stages, each independently testable:

1. **Extract** (`extractors.py`) — dispatch by file type to a tuned extractor that produces
   normalized chunks, each with a human-readable `locator`.
2. **Load** (`db.py`, `schema.sql`) — upsert documents and chunks into DuckDB; a stable
   `doc_id = hash(path + modified_time)` makes re-ingestion idempotent.
3. **Enrich** (`enrich.py`, `config.py`) — per effort tier, attach cheap keyword tags or
   LLM-generated summaries + tags.
4. **Index & Query** (`db.py`, `query.py`, `embed.py`, `vector_store.py`) — rebuild the BM25
   full-text index, optionally embed chunks into vectors, then serve ranked results filtered by
   type/tag/source through the selected retrieval mode.

The catalog schema separates `documents`, `chunks`, `chunk_embeddings`, `catalog_meta`,
`doc_metadata`, and `tags`.

**Why fuse on rank rather than on score.** A BM25 score and a cosine similarity live on different,
unbounded, query-dependent scales, so blending them into one number needs a fudge factor that has
to be re-tuned per corpus. RRF scores each chunk `1/(k + rank)` in every list it appears in and
sums, so a chunk both retrievers ranked well beats one that only a single retriever loved. `k=60`
is the value from the original RRF paper.

**Why vectors live in their own table.** An in-place `UPDATE chunks SET embedding = ?` on a
variable-length `FLOAT[]` column crashes DuckDB natively on catalogs whose row groups were written
by an older build. Inserting into a separate `chunk_embeddings` table never rewrites those row
groups, so it sidesteps the crash. Catalogs created before this change are migrated automatically
on open.

**Why the vector store sits behind an interface.** `vector_store.py` defines a `VectorStore` ABC
with two implementations, picked by `VECTOR_STORE=duckdb|pgvector`:

- **DuckDB** (default) — exact brute-force cosine over `chunk_embeddings`, no service to run,
  exact by construction and therefore the honest baseline to measure an approximate store against.
- **pgvector** — vectors in PostgreSQL behind an HNSW cosine index. Postgres holds the vector, the
  model lock and the two filter fields that never change for a chunk (`source_type`, `source`);
  the DuckDB catalog stays the source of truth for text, locators and tags, and hits are hydrated
  from it by `chunk_id`. Because the two stores cannot share a transaction, each vector records a
  hash of the text it was computed from: a chunk rewritten under the same id counts as missing for
  the backfill, is invisible to search, and is pruned. Filtered queries use pgvector's iterative
  index scan so a selective filter still fills the result page.

`tests/test_store_contract.py` runs one behavioural contract (model lock, upsert, missing-chunk
worklist, ranking, every filter, re-ingest staleness, hybrid search through the query layer)
against both backends; CI provides a pgvector service container for it.

### Service architecture

```mermaid
flowchart LR
    U([client]) -->|"GET /search · POST /answer"| API["FastAPI service<br/>(catalog opened read-only)"]
    API -->|BM25 over chunks| CAT[("DuckDB catalog<br/>documents · chunks · tags")]
    API -->|"query vector, top-k by cosine"| PG[("PostgreSQL + pgvector<br/>HNSW index")]
    API -->|"embed query · generate answer"| LLM["OpenAI-compatible endpoint<br/>(bundled Ollama by default)"]
    PG -. "chunk ids → text + locators" .-> CAT
    SEED["seed job (one-shot)<br/>ingest + embed"] --> CAT
    SEED --> PG
```

`/search` fuses BM25 and vector rankings with RRF; `/answer` retrieves the top passages, numbers
them, asks the model to answer only from them and cite each claim as `[n]`, then maps every
citation back to its chunk, file and locator. Out-of-range citations are dropped, and a question
with no matching passage is refused without a model call.

## Tech Stack

- **Language:** Python 3.12
- **Catalog & search:** DuckDB 1.5 (single-file database, native FTS / BM25, and exact cosine
  over stored embeddings)
- **Extraction:** PyMuPDF (PDF), python-docx (Word), openpyxl (Excel), pandas (CSV/TSV),
  BeautifulSoup4 (HTML), Pillow (images)
- **LLM integration:** langchain-openai against any **OpenAI-compatible** gateway (vision OCR +
  enrichment), configured via environment variables
- **Optional Google Drive source:** R's `googledrive`/`googlesheets4` bridged through `rpy2`
- **Retrieval:** BM25 + dense embeddings fused with Reciprocal Rank Fusion (k=60), behind a
  swappable `VectorStore` interface (DuckDB exact cosine, or PostgreSQL 17 + pgvector 0.8 HNSW)
- **Service:** FastAPI + uvicorn; Docker Compose stack with digest-pinned images, a CPU-only
  Ollama (`nomic-embed-text` embeddings, `llama3.2:3b` answers), non-root containers
- **Observability:** OpenTelemetry SDK + OTLP/HTTP exporter (no vendor SDK), Langfuse v3
  self-hosted in an optional compose overlay
- **Testing:** pytest (111 tests; 6 of them need a pgvector database and skip without one),
  reportlab for synthetic PDF fixtures; retrieval tests run offline against a deterministic
  stand-in embedder, so no API key is needed to run the suite

## Getting Started

### Prerequisites

- Python 3.12 on PATH (from [python.org](https://www.python.org/) — tick "Add to PATH" on Windows)

### Installation

```bash
git clone https://github.com/Drzymek92/document-librarian.git
cd document-librarian
python -m venv .venv
.venv\Scripts\activate        # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
cp config/.env.example config/.env   # then fill in your LLM gateway values
```

LLM-backed features (image OCR, the `high` effort tier, and embeddings) need an OpenAI-compatible
endpoint — set `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` in `config/.env`. The default `low`
tier works without any LLM for all text-based formats, and BM25 search needs no LLM at all.

### Usage

```bash
# Ingest a local folder (economical tier)
python -m scripts.ingest local ./docs --effort low

# Query the catalog — `auto` uses hybrid if the catalog has vectors, else BM25
python -m scripts.query "client feedback" --type pdf --tag transcription --limit 5

# Embed the catalog's chunks to unlock vector and hybrid search
python -m scripts.embed_backfill --db catalog/librarian.duckdb

# Pick a retrieval mode explicitly
python -m scripts.query "why did the export fail" --mode hybrid
python -m scripts.query "ERR_LOCALE_MISMATCH" --mode bm25

# Run the test suite (no API key required)
pytest tests/
```

Ingest flags: `--effort {low,high}`, `--no-enrich`, `--db <path>`.
Query flags: `--mode {auto,bm25,vector,hybrid}`, `--type` (repeatable), `--tag` (repeatable),
`--source {local,gdrive}`, `--limit`.
Backfill flags: `--db <path>`, `--model <name>`, `--doc-id <id>`.

Embedding is a separate, resumable pass rather than part of ingest: cost stays opt-in, and a run
that dies halfway keeps the vectors it already wrote. The first backfill **locks the catalog to one
embedding model** — a 1536-d vector and a 3072-d vector cannot be compared, so a later `--model`
is ignored (with a warning) until the catalog is re-embedded.

### Run the service stack (Docker Compose)

```bash
cp .env.example .env                       # then set POSTGRES_PASSWORD (e.g. openssl rand -hex 16)
docker compose up -d --build --wait        # pgvector + Ollama → seed demo corpus → API healthy

curl http://127.0.0.1:8000/health
curl -G http://127.0.0.1:8000/search --data-urlencode "q=how do I roll back a release"

# /answer needs a chat model in the bundled Ollama (once per volume, ~2 GB)
docker compose exec ollama ollama pull llama3.2:3b
curl -X POST http://127.0.0.1:8000/answer -H 'Content-Type: application/json' \
     -d '{"question": "When should a canary release be rolled back?"}'

docker compose down                        # add -v to drop the catalog, vectors and models
```

The seed job ingests `demo/corpus/` (five short, fictional team documents written for this demo)
and embeds it into pgvector; point its `/corpus` mount at your own folder to search your files.
Only the API is published, and only on `127.0.0.1`; the database and Ollama stay on the
compose-internal network. Interactive API docs are at `http://127.0.0.1:8000/docs`.

To run the API without compose against an existing catalog (DuckDB vectors, no extra services):

```bash
uvicorn scripts.api:app --host 127.0.0.1 --port 8000    # reads LIBRARIAN_DB, VECTOR_STORE
```

The images carry no credentials and no catalog data and run as non-root users; base images are
pinned by digest. CI builds the image as its own fast gate, then brings the whole stack up, waits
for it to turn healthy, and asserts that a real hybrid `/search` returns ranked hits.

### Tracing (optional, self-hosted Langfuse)

Set `LIBRARIAN_TRACING=otlp` and the service emits OpenTelemetry spans over OTLP/HTTP; leave it
unset (the default, and what CI runs) and the service's own code loads no OpenTelemetry module
(langchain's `langsmith` dependency still probes for the installed package on import; nothing is
configured or exported).
`compose.langfuse.yaml` is an overlay that runs a self-hosted **Langfuse v3** (web, worker,
Postgres, ClickHouse, Redis, MinIO) beside the stack, creates its org, project and API key pair
on first start, and points the API at it:

```bash
# once: fill the LANGFUSE_* lines in .env (see .env.example), e.g.
#   LANGFUSE_SALT=$(openssl rand -hex 16)   LANGFUSE_ENCRYPTION_KEY=$(openssl rand -hex 32)
#   LANGFUSE_INIT_PROJECT_PUBLIC_KEY=pk-lf-$(openssl rand -hex 16)   (and sk-lf-… for the secret)
docker compose -f compose.yaml -f compose.langfuse.yaml up -d --build --wait

curl -G http://127.0.0.1:8000/search --data-urlencode "q=how do I roll back a release"
# then open http://127.0.0.1:3000 and sign in with LANGFUSE_INIT_USER_EMAIL / _PASSWORD

docker compose -f compose.yaml -f compose.langfuse.yaml down     # -v also drops the traces
```

A plain `docker compose up` never reads the overlay, so it starts exactly what it did before.
Each request is one trace:

```
GET /search                         POST /answer
└─ retrieve        (chain)          ├─ retrieve        (chain) ── same subtree as /search
   ├─ retrieve.bm25    (retriever)  └─ generate        (generation)
   ├─ retrieve.vector  (retriever)       model, prompt messages, answer,
   │  └─ embed.query   (embedding)       token usage (input / output / total)
   └─ fuse.rrf                           when the endpoint reports it
```

Retriever and fusion spans record the query and the ranked chunk ids, files and scores; the
generation records the full prompt and answer. Attributes use Langfuse's OTel names
(`langfuse.observation.type`, `…model.name`, `…usage_details`, `langfuse.trace.name`) plus the
`gen_ai.*` conventions, and no Langfuse SDK is involved, so any OTLP/HTTP collector works too (set
the standard `OTEL_EXPORTER_OTLP_*` variables instead of `LANGFUSE_HOST`).

**Scope:** this is a self-hosted, local, single-user setup. Langfuse is published on
`127.0.0.1` only, its own product telemetry is switched off, and every credential comes from the
gitignored `.env`. Traces contain the questions, the retrieved passages and the answers, which is
why tracing is opt-in. The overlay is sized for a laptop, not hardened for a shared deployment
(no TLS, no SSO, no retention policy).

### Scope

This is a self-directed portfolio project. It runs locally and in CI; it has not served production
traffic, and nothing here is tuned for scale beyond a single-replica service over one catalog.

### Google Drive support (optional)

Google Drive ingestion is an optional extra that requires [R](https://www.r-project.org/) plus the
`googledrive`, `googlesheets4`, `readr`, `dplyr`, and `gargle` R packages, bridged via `rpy2`:

```bash
pip install -r requirements-gdrive.txt
python -m scripts.ingest gdrive <FOLDER_ID> --effort low
```

The first run opens a browser for one-time authentication; the token is cached and reused after.

## Project Structure

```
document-librarian/
├── scripts/
│   ├── api.py             # FastAPI service: /search, /answer, /health
│   ├── answer.py          # retrieval-augmented answers with chunk citations
│   ├── seed.py            # one-shot: pull embedding model, ingest, embed (compose `seed`)
│   ├── ingest.py          # CLI entry: walk source → extract → enrich → load
│   ├── query.py           # CLI entry: hybrid/bm25/vector/auto search with filters
│   ├── embed.py           # dense embeddings via any OpenAI-compatible endpoint
│   ├── embed_backfill.py  # CLI entry: embed chunks that have no vector yet
│   ├── vector_store.py    # VectorStore interface: DuckDB cosine + pgvector (HNSW)
│   ├── extractors.py      # per-file-type extraction into located chunks
│   ├── db.py / schema.sql # DuckDB catalog + FTS index
│   ├── enrich.py          # summaries/tags per effort tier
│   ├── config.py          # effort tiers → model + enrichment selection
│   ├── llm_client.py       # OpenAI-compatible LLM access
│   ├── tracing.py         # opt-in OpenTelemetry spans, OTLP/HTTP export (Langfuse-ready)
│   ├── gdrive_*.py        # optional Google Drive listing/export/auth
│   └── manifest.py        # build a low-token descriptive index of a catalog
├── tests/                 # 111 pytest tests + fixtures
├── demo/corpus/           # small fictional corpus the compose stack seeds
├── docker/ollama-cpu/     # CPU-only Ollama image (checksum-pinned release)
├── Dockerfile             # service image (non-root, digest-pinned base)
├── compose.yaml           # api + pgvector + ollama + seed
├── compose.langfuse.yaml  # optional overlay: self-hosted Langfuse v3 + tracing on
├── .env.example           # compose settings (copy to .env)
├── config/.env.example    # CLI settings
├── requirements.txt
└── .github/workflows/ci.yml
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
