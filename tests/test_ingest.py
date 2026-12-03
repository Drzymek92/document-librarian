import os

from scripts import db, extractors, ingest


def _con(tmp_path):
    con = db.connect(str(tmp_path / "catalog.duckdb"))
    db.init_schema(con)
    return con


def test_ingest_local_folder(tmp_path, sample_dir, monkeypatch):
    # Avoid a live LLM call for the image fixture: stub the vision transcriber.
    monkeypatch.setattr(
        extractors, "_default_vision_transcribe", lambda path, model: "Receipt 99.50"
    )
    con = _con(tmp_path)
    n_docs, n_chunks = ingest.ingest_local_folder(con, sample_dir, effort="low")

    # 6 base + table_memo.docx, locale.csv, guide.md, scanned.pdf
    # + feedback.json, events.jsonl, prices.tsv, page.html
    assert n_docs == 14
    assert n_chunks > 0

    types = {r[0] for r in con.execute("SELECT DISTINCT source_type FROM documents").fetchall()}
    assert types == {"csv", "xlsx", "pdf", "docx", "text", "image", "json", "html"}

    # full-text search spans the ingested corpus
    results = db.search(con, "fox")
    assert results
    assert all(r[0] for r in con.execute("SELECT source FROM documents").fetchall())


def test_reingest_is_idempotent(tmp_path, sample_dir, monkeypatch):
    monkeypatch.setattr(
        extractors, "_default_vision_transcribe", lambda path, model: "Receipt 99.50"
    )
    con = _con(tmp_path)
    ingest.ingest_local_folder(con, sample_dir, effort="low")
    first = con.execute("SELECT count(*) FROM documents").fetchone()[0]
    ingest.ingest_local_folder(con, sample_dir, effort="low")
    second = con.execute("SELECT count(*) FROM documents").fetchone()[0]
    assert first == second  # same files, same mtime -> same doc_ids, no duplicates


def test_existing_versions_tracks_source(tmp_path, sample_dir, monkeypatch):
    monkeypatch.setattr(
        extractors, "_default_vision_transcribe", lambda path, model: "x"
    )
    con = _con(tmp_path)
    ingest.ingest_local_folder(con, sample_dir, effort="low")
    # local rows are recorded under source='local'; gdrive map is empty
    assert db.existing_versions(con, "gdrive") == {}
    assert len(db.existing_versions(con, "local")) == 14


def _write(folder, name: str, text: str):
    p = folder / name
    p.write_text(text, encoding="utf-8")
    return p


def _counts(con) -> tuple[int, int]:
    return (
        con.execute("SELECT count(*) FROM documents").fetchone()[0],
        con.execute("SELECT count(*) FROM chunks").fetchone()[0],
    )


def test_reingest_after_mtime_change_replaces_old_version(tmp_path):
    """#2393: a touched file used to be added a second time, leaving the old copy."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    p = _write(corpus, "a.md", "# A\n\nalpha text about foxes")
    _write(corpus, "b.md", "# B\n\nbeta text about owls")
    con = _con(tmp_path)
    ingest.ingest_local_folder(con, corpus, effort="low", do_enrich=False)
    before = _counts(con)
    old_id = con.execute("SELECT doc_id FROM documents WHERE filename = 'a.md'").fetchone()[0]
    db.set_tags(con, old_id, ["stale"])
    db.set_metadata(con, old_id, {"k": "v"})
    con.execute(
        "INSERT INTO chunk_embeddings (chunk_id, doc_id, embedding) VALUES (?, ?, ?)",
        [db.chunk_id_for(old_id, 0), old_id, [0.1, 0.2]],
    )

    st = p.stat()
    os.utime(p, (st.st_atime, st.st_mtime + 60))  # same path, same text, new mtime
    ingest.ingest_local_folder(con, corpus, effort="low", do_enrich=False)

    assert _counts(con) == before
    new_id = con.execute("SELECT doc_id FROM documents WHERE filename = 'a.md'").fetchone()[0]
    assert new_id != old_id
    for table in ("chunks", "chunk_embeddings", "tags", "doc_metadata"):
        n = con.execute(f"SELECT count(*) FROM {table} WHERE doc_id = ?", [old_id]).fetchone()[0]
        assert n == 0, f"{table} still holds rows of the superseded version"
    n_new = con.execute("SELECT count(*) FROM chunks WHERE doc_id = ?", [new_id]).fetchone()[0]
    assert n_new == before[1] - 1  # b.md holds the other chunk


def test_edited_file_is_replaced_not_added(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    p = _write(corpus, "a.md", "# A\n\noriginal wording")
    con = _con(tmp_path)
    ingest.ingest_local_folder(con, corpus, effort="low", do_enrich=False)
    p.write_text("# A\n\nrevised wording", encoding="utf-8")
    st = p.stat()
    os.utime(p, (st.st_atime, st.st_mtime + 60))
    ingest.ingest_local_folder(con, corpus, effort="low", do_enrich=False)

    assert _counts(con)[0] == 1
    texts = " ".join(r[0] for r in con.execute("SELECT text FROM chunks").fetchall())
    assert "revised" in texts and "original" not in texts


def test_unchanged_file_is_skipped(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write(corpus, "a.md", "# A\n\nalpha")
    con = _con(tmp_path)
    assert ingest.ingest_local_folder(con, corpus, effort="low", do_enrich=False) == (1, 1)

    calls = []
    real = extractors.extract
    monkeypatch.setattr(extractors, "extract", lambda *a, **k: calls.append(a) or real(*a, **k))
    assert ingest.ingest_local_folder(con, corpus, effort="low", do_enrich=False) == (0, 0)
    assert calls == []  # not re-extracted
    # --full forces it
    assert ingest.ingest_local_folder(
        con, corpus, effort="low", do_enrich=False, incremental=False
    ) == (1, 1)
    assert _counts(con) == (1, 1)


def test_other_sources_are_not_superseded(tmp_path):
    """Superseding is scoped by (source, source_id): a gdrive doc whose source_id happens
    to equal a local path must survive a local re-ingest."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    p = _write(corpus, "a.md", "# A\n\nalpha")
    con = _con(tmp_path)
    db.upsert_document(con, {
        "doc_id": "gdrive-doc", "path": "x", "filename": "a.md", "source": "gdrive",
        "source_id": str(p.resolve()), "source_modified": "t0",
    })
    ingest.ingest_local_folder(con, corpus, effort="low", do_enrich=False)
    st = p.stat()
    os.utime(p, (st.st_atime, st.st_mtime + 60))
    ingest.ingest_local_folder(con, corpus, effort="low", do_enrich=False)
    sources = sorted(r[0] for r in con.execute("SELECT source FROM documents").fetchall())
    assert sources == ["gdrive", "local"]
