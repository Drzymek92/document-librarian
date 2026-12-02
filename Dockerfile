# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
# Document Librarian — one image for the HTTP service (default CMD), the seed job and the CLIs.
#
#   docker build -t document-librarian .
#   docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/catalog:/data:ro" document-librarian
#
# Pinned by digest: a re-pushed tag cannot change what gets built. The tag stays for readability.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies in their own layer, before the source: application code changes far
# more often than requirements.txt, so pip install stays cached across code edits.
COPY requirements.txt ./
RUN pip install -r requirements.txt

# Nothing here needs root. /data (and the log dir) are created owned by the app user: a
# named volume mounted at /data inherits that ownership, so the seed job can write the
# catalog.
RUN useradd --create-home --uid 10001 librarian \
 && mkdir -p /data /app/logs && chown librarian:librarian /data /app/logs
USER librarian

# DuckDB fetches its full-text-search extension on first use; do it at build time so
# a running container needs no outbound network to answer a query.
RUN python -c "import duckdb; duckdb.connect().execute('INSTALL fts')"

COPY --chown=librarian:librarian scripts/ ./scripts/

# No credentials are baked in: the LLM gateway and the vector-store password are
# supplied at run time (see compose.yaml and .env.example). The catalog is state,
# not code, so it is mounted at /data rather than built in.
ENV LIBRARIAN_DB=/data/librarian.duckdb
EXPOSE 8000
CMD ["uvicorn", "scripts.api:app", "--host", "0.0.0.0", "--port", "8000"]
