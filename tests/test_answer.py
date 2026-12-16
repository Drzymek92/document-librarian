"""Citation mapping for /answer — pure functions, no model call."""
from scripts import answer, db, ingest, extractors

HITS = [
    {"chunk_id": "c1", "doc_id": "d1", "filename": "a.md", "locator": "section 'Setup'",
     "source_uri": "/a.md", "text": "Run the installer   first."},
    {"chunk_id": "c2", "doc_id": "d2", "filename": "b.pdf", "locator": "page 3",
     "source_uri": "/b.pdf", "text": "Then restart."},
]


def test_prompt_numbers_passages_with_their_locators():
    p = answer.build_prompt("How?", HITS)
    assert "[1] (a.md, section 'Setup')\nRun the installer first." in p
    assert "[2] (b.pdf, page 3)" in p
    assert p.endswith("Question: How?")


def test_citations_are_ordered_deduplicated_and_in_range():
    text = "Install [2] then [1][2]; also [7] and [0]."
    assert answer.extract_citations(text, 2) == [2, 1]


def test_answer_maps_citations_back_to_chunks(tmp_path, sample_dir, monkeypatch):
    monkeypatch.setattr(extractors, "_default_vision_transcribe", lambda p, m: "Receipt 99.50")
    con = db.connect(str(tmp_path / "a.duckdb"))
    db.init_schema(con)
    ingest.ingest_local_folder(con, sample_dir, effort="low")
    seen = {}

    def fake_llm(prompt, system=None):
        seen["prompt"], seen["system"] = prompt, system
        return "The fox is quick [1]. Unsupported [9]."

    out = answer.answer(con, "quick brown fox", limit=3, llm=fake_llm)
    assert out["mode"] == "bm25"
    assert [c["n"] for c in out["citations"]] == [1]
    assert out["citations"][0]["locator"]
    assert "ONLY the numbered passages" in seen["system"]
    assert out["passages"] == seen["prompt"].count("\n[")


def test_no_hits_means_no_model_call(tmp_path, sample_dir, monkeypatch):
    monkeypatch.setattr(extractors, "_default_vision_transcribe", lambda p, m: "Receipt 99.50")
    con = db.connect(str(tmp_path / "b.duckdb"))
    db.init_schema(con)
    ingest.ingest_local_folder(con, sample_dir, effort="low")

    def boom(*a, **k):
        raise AssertionError("the model must not be called without passages")

    out = answer.answer(con, "zzzqqq nonexistentterm", llm=boom)
    assert out["citations"] == [] and out["passages"] == 0
    assert out["answer"] == answer.NO_MATCH_ANSWER



def _fox_catalog(tmp_path, sample_dir, monkeypatch, name):
    monkeypatch.setattr(extractors, "_default_vision_transcribe", lambda p, m: "Receipt 99.50")
    con = db.connect(str(tmp_path / name))
    db.init_schema(con)
    ingest.ingest_local_folder(con, sample_dir, effort="low")
    return con


def test_a_citation_only_reply_is_retried_once(tmp_path, sample_dir, monkeypatch):
    con = _fox_catalog(tmp_path, sample_dir, monkeypatch, "r.duckdb")
    calls = []

    def llm(prompt, system=None):
        calls.append(prompt)
        return "[1]" if len(calls) == 1 else "The fox is quick [1]."

    out = answer.answer(con, "quick brown fox", limit=3, llm=llm)
    assert out["retried"] is True and len(calls) == 2
    assert calls[1].endswith(answer.RETRY_NUDGE)
    assert out["answer"] == "The fox is quick [1]." and [c["n"] for c in out["citations"]] == [1]


def test_a_reply_with_a_claim_is_not_retried(tmp_path, sample_dir, monkeypatch):
    con = _fox_catalog(tmp_path, sample_dir, monkeypatch, "n.duckdb")
    calls = []

    def llm(prompt, system=None):
        calls.append(prompt)
        return "The fox is quick [1]."

    out = answer.answer(con, "quick brown fox", limit=3, llm=llm)
    assert out["retried"] is False and len(calls) == 1


def test_citation_only_detection():
    assert answer.is_citation_only("[1]") and answer.is_citation_only(" [1][2]. ")
    assert not answer.is_citation_only("Kept for a year [1].")
