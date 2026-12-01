"""The vector-store seam.

Retrieval talks to a `VectorStore`, never to a specific database. Two backends ship:

  duckdb    (default) exact brute-force cosine over the catalog's own
            `chunk_embeddings` table — no extra service, exact by construction,
            fast enough at catalog scale.
  pgvector  vectors in PostgreSQL + pgvector behind an HNSW index — a separate,
            managed service (Azure Database for PostgreSQL offers the extension).

Pick one with `VECTOR_STORE=duckdb|pgvector`; the query layer depends on the
interface only, so nothing above this module changes.

Filters are passed as a `Filters` value object rather than as SQL, precisely so a
backend can translate them into its own filter dialect.
"""
import hashlib
import os
import re
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass

import duckdb

from scripts import db
from scripts.logger import get_logger

logger = get_logger("vector_store")


@dataclass(frozen=True)
class Filters:
    """Metadata restrictions applied alongside vector similarity."""

    types: list[str] | None = None
    tags: list[str] | None = None
    source: str | None = None


class VectorStore(ABC):
    """Storage and similarity search for per-chunk embeddings."""

    @abstractmethod
    def locked_model(self) -> str | None:
        """The embedding model this store's vectors were built with, or None if
        nothing has been embedded yet."""

    @abstractmethod
    def ensure_model(self, requested: str) -> str:
        """Lock the store to `requested` on first use; afterwards return the
        already-locked model so vector dimensionality stays consistent."""

    @abstractmethod
    def upsert(self, items: list[tuple[str, list[float]]]) -> int:
        """Store [(chunk_id, vector), ...]; returns how many were written."""

    @abstractmethod
    def missing_chunks(self, doc_id: str | None = None) -> list[tuple[str, str]]:
        """[(chunk_id, text)] for chunks with no vector yet — the backfill worklist."""

    @abstractmethod
    def count(self) -> int:
        """How many chunk vectors the store holds."""

    def prune_orphans(self) -> int:
        """Drop vectors whose chunk no longer exists in the catalog; returns how many.

        A no-op for stores that live inside the catalog (re-ingesting a document
        deletes its vectors in the same transaction). A store that lives elsewhere
        cannot share that transaction, so the backfill calls this to catch up.
        """
        return 0

    @abstractmethod
    def search(
        self, query_vec: list[float], limit: int = 10, filters: Filters | None = None
    ) -> list[dict]:
        """Rank chunks by similarity to `query_vec`, most similar first."""


class DuckDBVectorStore(VectorStore):
    """Exact cosine search over the catalog's own `chunk_embeddings` table.

    No separate service and no index to build or keep warm: results are exact by
    construction, which also makes it the honest baseline to measure an approximate
    store against.
    """

    def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
        self.con = con

    def locked_model(self) -> str | None:
        return db.get_meta(self.con, "embedding_model")

    def ensure_model(self, requested: str) -> str:
        return db.ensure_embed_model(self.con, requested)

    def upsert(self, items: list[tuple[str, list[float]]]) -> int:
        return db.store_embeddings(self.con, items)

    def missing_chunks(self, doc_id: str | None = None) -> list[tuple[str, str]]:
        return db.chunks_without_embeddings(self.con, doc_id)

    def search(
        self, query_vec: list[float], limit: int = 10, filters: Filters | None = None
    ) -> list[dict]:
        f = filters or Filters()
        return db.vector_search(
            self.con, query_vec, limit=limit,
            types=f.types, tags=f.tags, source=f.source,
        )

    def count(self) -> int:
        return db.embedding_count(self.con)


def _text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


_IDENT = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")

# One PostgreSQL connection per (dsn, table) per process. psycopg serialises use of
# a connection across threads, which is all a single-replica service needs; the
# catalog query and the vector query are each a few milliseconds.
_PG_CONNECTIONS: dict[tuple[str, str], object] = {}
_PG_LOCK = threading.Lock()


def _pg_connect(dsn: str, table: str):
    import psycopg
    from pgvector.psycopg import register_vector

    key = (dsn, table)
    with _PG_LOCK:
        conn = _PG_CONNECTIONS.get(key)
        if conn is None or conn.closed:
            conn = psycopg.connect(dsn, autocommit=True, connect_timeout=10)
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(conn)
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS {table}_meta "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            _PG_CONNECTIONS[key] = conn
        return conn


class PgVectorStore(VectorStore):
    """Chunk vectors in PostgreSQL + pgvector, searched through an HNSW index.

    The split of responsibilities: Postgres holds the vector, the model lock and
    the two filterable fields that never change for a given chunk (`source_type`,
    `source` — a document's id is a hash of its path and version, so a changed file
    is a new document). The DuckDB catalog stays the source of truth for text,
    locators and tags, and search results are hydrated from it by `chunk_id`.
    Tags are resolved against the catalog at query time rather than copied, so
    re-tagging a document never leaves stale filter data in the vector store.

    Each vector also records a hash of the text it was computed from. The store
    cannot share the catalog's transaction, so if a chunk is rewritten under the
    same id its old vector would otherwise look current: a hash mismatch makes it
    count as missing for the backfill, invisible to search, and pruned.

    The table is created on the first upsert, when the vector dimension is known:
    an HNSW index needs a fixed-width `vector(n)` column.
    """

    def __init__(self, con: duckdb.DuckDBPyConnection, dsn: str,
                 table: str = "chunk_vectors") -> None:
        if not _IDENT.match(table):
            raise ValueError(f"Invalid pgvector table name: {table!r}")
        self.con = con
        self.table = table
        self.pg = _pg_connect(dsn, table)

    # --- model lock -------------------------------------------------------

    def _get_meta(self, key: str) -> str | None:
        row = self.pg.execute(
            f"SELECT value FROM {self.table}_meta WHERE key = %s", [key]
        ).fetchone()
        return row[0] if row else None

    def locked_model(self) -> str | None:
        return self._get_meta("embedding_model")

    def ensure_model(self, requested: str) -> str:
        # INSERT .. ON CONFLICT DO NOTHING makes the first writer win even if two
        # backfills race; everyone then reads back the same lock.
        self.pg.execute(
            f"INSERT INTO {self.table}_meta (key, value) VALUES ('embedding_model', %s) "
            "ON CONFLICT (key) DO NOTHING",
            [requested],
        )
        locked = self.locked_model()
        if locked != requested:
            logger.warning(
                f"Vector store is locked to embedding model '{locked}'; ignoring "
                f"requested '{requested}'. Re-embed into a fresh table to switch."
            )
        return locked

    # --- writes -----------------------------------------------------------

    def _table_exists(self) -> bool:
        return self.pg.execute(
            "SELECT to_regclass(%s) IS NOT NULL", [self.table]
        ).fetchone()[0]

    def _ensure_table(self, dim: int) -> None:
        locked_dim = self._get_meta("dimension")
        if locked_dim is not None and int(locked_dim) != dim:
            raise ValueError(
                f"Vector dimension {dim} does not match the store's {locked_dim}."
            )
        self.pg.execute(
            f"CREATE TABLE IF NOT EXISTS {self.table} ("
            " chunk_id TEXT PRIMARY KEY,"
            " doc_id TEXT NOT NULL,"
            " source_type TEXT,"
            " source TEXT,"
            " text_hash TEXT NOT NULL,"
            f" embedding vector({dim}) NOT NULL)"
        )
        self.pg.execute(
            f"CREATE INDEX IF NOT EXISTS {self.table}_hnsw ON {self.table} "
            "USING hnsw (embedding vector_cosine_ops)"
        )
        self.pg.execute(
            f"CREATE INDEX IF NOT EXISTS {self.table}_doc ON {self.table} (doc_id)"
        )
        self.pg.execute(
            f"INSERT INTO {self.table}_meta (key, value) VALUES ('dimension', %s) "
            "ON CONFLICT (key) DO NOTHING",
            [str(dim)],
        )

    def upsert(self, items: list[tuple[str, list[float]]]) -> int:
        if not items:
            return 0
        import numpy as np

        self._ensure_table(len(items[0][1]))
        ids = [cid for cid, _ in items]
        meta = {
            row[0]: row[1:]
            for row in self.con.execute(
                "SELECT c.chunk_id, c.doc_id, d.source_type, d.source, c.text "
                "FROM chunks c JOIN documents d USING (doc_id) "
                f"WHERE c.chunk_id IN ({','.join('?' for _ in ids)})",
                ids,
            ).fetchall()
        }
        rows = [
            (cid, *meta[cid][:3], _text_hash(meta[cid][3]), np.asarray(vec, dtype=np.float32))
            for cid, vec in items
            if cid in meta  # a chunk deleted since the worklist was built
        ]
        with self.pg.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} "
                "(chunk_id, doc_id, source_type, source, text_hash, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (chunk_id) DO UPDATE SET "
                "text_hash = EXCLUDED.text_hash, embedding = EXCLUDED.embedding",
                rows,
            )
        return len(rows)

    def _stored_hashes(self) -> dict[str, str]:
        if not self._table_exists():
            return {}
        return dict(self.pg.execute(f"SELECT chunk_id, text_hash FROM {self.table}").fetchall())

    def missing_chunks(self, doc_id: str | None = None) -> list[tuple[str, str]]:
        sql = "SELECT chunk_id, text FROM chunks"
        params: list = []
        if doc_id is not None:
            sql += " WHERE doc_id = ?"
            params.append(doc_id)
        sql += " ORDER BY doc_id, ordinal"
        have = self._stored_hashes()
        return [(cid, text) for cid, text in self.con.execute(sql, params).fetchall()
                if have.get(cid) != _text_hash(text)]

    def prune_orphans(self) -> int:
        have = self._stored_hashes()
        if not have:
            return 0
        live = {cid: _text_hash(text)
                for cid, text in self.con.execute("SELECT chunk_id, text FROM chunks").fetchall()}
        stale = [cid for cid, h in have.items() if live.get(cid) != h]
        if not stale:
            return 0
        self.pg.execute(f"DELETE FROM {self.table} WHERE chunk_id = ANY(%s)", [stale])
        logger.info(f"Pruned {len(stale)} vectors whose chunk left or changed in the catalog")
        return len(stale)

    # --- reads ------------------------------------------------------------

    def search(
        self, query_vec: list[float], limit: int = 10, filters: Filters | None = None
    ) -> list[dict]:
        import numpy as np

        if not self._table_exists():
            return []
        f = filters or Filters()
        where: list[str] = []
        params: list = []
        if f.types:
            where.append("source_type = ANY(%s)")
            params.append(list(f.types))
        if f.source:
            where.append("source = %s")
            params.append(f.source)
        if f.tags:
            doc_ids = [r[0] for r in self.con.execute(
                f"SELECT DISTINCT doc_id FROM tags WHERE tag IN "
                f"({','.join('?' for _ in f.tags)})", list(f.tags),
            ).fetchall()]
            if not doc_ids:
                return []
            where.append("doc_id = ANY(%s)")
            params.append(doc_ids)

        qvec = np.asarray(query_vec, dtype=np.float32)
        sql = (
            f"SELECT chunk_id, text_hash, 1 - (embedding <=> %s) AS score FROM {self.table}"
            + (" WHERE " + " AND ".join(where) if where else "")
            + " ORDER BY embedding <=> %s LIMIT %s"
        )
        with self.pg.transaction():
            if where:
                # An HNSW scan filters AFTER the index walk, so a selective filter
                # could return fewer than `limit` rows. pgvector >= 0.8 can keep
                # walking the graph until enough rows pass (iterative scan).
                self.pg.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            ranked = self.pg.execute(sql, [qvec, *params, qvec, limit]).fetchall()
        return self._hydrate(ranked)

    def _hydrate(self, ranked: list[tuple[str, str, float]]) -> list[dict]:
        """Attach catalog rows to (chunk_id, text_hash, score), keeping the store's
        order and dropping any vector whose chunk is gone or has changed."""
        if not ranked:
            return []
        ids = [cid for cid, _, _ in ranked]
        cols = ["doc_id", "filename", "source_type", "source_uri", "summary",
                "chunk_id", "locator", "text"]
        rows = {
            row[5]: dict(zip(cols, row))
            for row in self.con.execute(
                "SELECT d.doc_id, d.filename, d.source_type, d.source_uri, d.summary, "
                "c.chunk_id, c.locator, c.text FROM chunks c "
                "JOIN documents d USING (doc_id) "
                f"WHERE c.chunk_id IN ({','.join('?' for _ in ids)})",
                ids,
            ).fetchall()
        }
        out = []
        for cid, text_hash, score in ranked:
            row = rows.get(cid)
            if row and _text_hash(row["text"]) == text_hash:
                out.append({**row, "score": float(score)})
        # relaxed_order iterative scans may return near-ties slightly out of order.
        out.sort(key=lambda r: r["score"], reverse=True)
        return out

    def count(self) -> int:
        if not self._table_exists():
            return 0
        return self.pg.execute(f"SELECT count(*) FROM {self.table}").fetchone()[0]


BACKENDS = ("duckdb", "pgvector")


def get_vector_store(
    con: duckdb.DuckDBPyConnection, backend: str | None = None
) -> VectorStore:
    """Build the configured vector store: `backend` if given, else `VECTOR_STORE`
    (default `duckdb`). The single place a backend gets wired in."""
    name = (backend or os.environ.get("VECTOR_STORE") or "duckdb").lower()
    if name == "duckdb":
        return DuckDBVectorStore(con)
    if name == "pgvector":
        dsn = os.environ.get("PGVECTOR_DSN")
        if not dsn:
            raise RuntimeError(
                "VECTOR_STORE=pgvector needs PGVECTOR_DSN, e.g. "
                "'host=localhost dbname=librarian user=librarian' "
                "(the password comes from PGPASSWORD, never the DSN)."
            )
        return PgVectorStore(con, dsn, table=os.environ.get("PGVECTOR_TABLE", "chunk_vectors"))
    raise ValueError(f"Unknown VECTOR_STORE '{name}'. Choose from {list(BACKENDS)}.")
