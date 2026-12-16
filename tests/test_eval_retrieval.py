"""The frozen question set, the retrieval metrics, and the BM25 regression gate.

The gate test ingests demo/corpus into a throwaway catalog and scores BM25 against
eval/baseline_retrieval.json: offline, no model, and exact, so it runs inside the
ordinary pytest job. Vector and hybrid are gated in CI's docker job instead, against
the compose stack's real embedding model (see .github/workflows/ci.yml).
"""
import re
from pathlib import Path

import pytest

from scripts import db, eval_retrieval as ev, ingest

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "demo" / "corpus"


@pytest.fixture(scope="module")
def corpus_con(tmp_path_factory):
    path = tmp_path_factory.mktemp("eval") / "eval.duckdb"
    con = db.connect(str(path))
    db.init_schema(con)
    ingest.ingest_local_folder(con, str(CORPUS), effort="low", do_enrich=False)
    yield con
    con.close()


@pytest.fixture(scope="module")
def questions():
    return ev.load_questions()


# --- metric functions -------------------------------------------------------

A, B, C, D = ("a.md", "A"), ("b.md", "B"), ("c.md", "C"), ("d.md", "D")


def test_hit_recall_and_reciprocal_rank():
    ranked = [A, B, C, D]
    assert ev.hit_at_k(ranked, {C}, 1) == 0.0
    assert ev.hit_at_k(ranked, {C}, 3) == 1.0
    assert ev.recall_at_k(ranked, {B, D}, 3) == 0.5
    assert ev.recall_at_k(ranked, {B, D}, 5) == 1.0
    assert ev.reciprocal_rank(ranked, {C, D}) == pytest.approx(1 / 3)
    assert ev.reciprocal_rank(ranked, {("z.md", "Z")}) == 0.0
    assert ev.first_gold_rank([], {A}) is None


def test_score_aggregates_overall_and_by_kind():
    qs = [
        {"id": "1", "question": "x", "kind": "keyword", "gold": [{"filename": "a.md", "locator": "A"}]},
        {"id": "2", "question": "y", "kind": "paraphrase", "gold": [{"filename": "d.md", "locator": "D"}]},
    ]
    out = ev.score(qs, {"1": [A, B], "2": [B, C]}, ks=(1, 3))
    assert out["overall"] == {"hit@1": 0.5, "hit@3": 0.5, "recall@3": 0.5, "mrr": 0.5}
    assert out["by_kind"]["keyword"]["mrr"] == 1.0
    assert out["by_kind"]["paraphrase"]["hit@3"] == 0.0
    assert out["first_gold_rank"] == {"1": 1, "2": None}


def test_compare_flags_drops_beyond_tolerance_only():
    base = {"tolerance": {"vector": 0.05},
            "modes": {"vector": {"overall": {"mrr": 0.80}, "first_gold_rank": {"q1": 1}}}}
    within = {"vector": {"overall": {"mrr": 0.76}, "first_gold_rank": {"q1": 2}}}
    beyond = {"vector": {"overall": {"mrr": 0.70}, "first_gold_rank": {"q1": None}}}
    better = {"vector": {"overall": {"mrr": 0.95}, "first_gold_rank": {"q1": 1}}}
    assert ev.compare(within, base) == []
    assert ev.compare(better, base) == []
    problems = ev.compare(beyond, base)
    assert problems and "vector mrr" in problems[0]
    assert any("q1 rank 1->None" in p for p in problems)


# --- the question set itself ------------------------------------------------

def test_question_set_shape(questions):
    assert len(questions) >= 100
    kinds = [q["kind"] for q in questions]
    assert kinds.count("paraphrase") >= 50
    assert len({q["id"] for q in questions}) == len(questions)


def test_every_question_has_a_split_and_both_splits_cover_every_section(questions):
    assert all(q.get("split") in ev.SPLITS for q in questions)
    sections = {(q["gold"][0]["filename"], q["gold"][0]["locator"]) for q in questions}
    for split in ev.SPLITS:
        part = ev.select_split(questions, split)
        assert {(q["gold"][0]["filename"], q["gold"][0]["locator"]) for q in part} == sections
        assert {q["kind"] for q in part} == {"keyword", "paraphrase"}
    assert len(ev.select_split(questions, "dev")) + len(ev.select_split(questions, "test")) \
        == len(questions)


def test_split_field_is_validated(tmp_path):
    bad = tmp_path / "q.jsonl"
    bad.write_text('{"id": "x", "question": "q", "kind": "keyword", "split": "train", '
                   '"gold": [{"filename": "a.md", "locator": "A"}]}\n')
    with pytest.raises(ValueError, match="split"):
        ev.load_questions(bad)


# --- uncertainty ------------------------------------------------------------

def test_bootstrap_ci_brackets_the_mean_and_is_deterministic():
    vals = [1.0] * 30 + [0.0] * 30
    lo, hi = ev.bootstrap_ci(vals)
    assert lo < 0.5 < hi
    assert (lo, hi) == ev.bootstrap_ci(vals)  # fixed seed
    assert ev.bootstrap_ci([1.0] * 10) == (1.0, 1.0)


def test_paired_bootstrap_separates_a_real_gain_from_none():
    a = [0.0, 1.0] * 30
    same = ev.paired_bootstrap(a, list(a))
    assert same["diff"] == 0 and same["p_b_not_better"] == 1.0
    better = ev.paired_bootstrap(a, [1.0] * 60)
    assert better["diff"] == 0.5 and better["ci95"][0] > 0 and better["p_b_not_better"] < 0.01
    with pytest.raises(ValueError):
        ev.paired_bootstrap([1.0], [1.0, 0.0])


def test_per_question_rebuilds_mrr_and_hits_from_ranks():
    qs = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    ranks = {"a": 1, "b": 4, "c": None}
    assert ev.per_question(qs, ranks, "mrr") == [1.0, 0.25, 0.0]
    assert ev.per_question(qs, ranks, "hit@3") == [1.0, 0.0, 0.0]


def test_every_gold_label_names_a_real_chunk(corpus_con, questions):
    chunks = set(corpus_con.execute(
        "SELECT d.filename, c.locator FROM chunks c JOIN documents d USING (doc_id)"
    ).fetchall())
    missing = [(q["id"], g) for q in questions for g in ev.gold_keys(q) if g not in chunks]
    assert not missing, missing


_STOP = set(
    "a an the and or of to in on for is are be do does did i we us our my me you your it "
    "its this that what which who when how why can should must will with from by at as if "
    "once they them their there has have get gets so any anything all each one two own "
    "just else s t".split()
)


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


def test_paraphrases_share_few_words_with_their_gold_chunk(corpus_con, questions):
    """A 'paraphrase' item must be hard for term matching: at most two of its
    content words appear in its gold chunk(s). Keeps the label honest."""
    text = {(f, loc): t for f, loc, t in corpus_con.execute(
        "SELECT d.filename, c.locator, c.text FROM chunks c JOIN documents d USING (doc_id)"
    ).fetchall()}
    for q in questions:
        if q["kind"] != "paraphrase":
            continue
        gold_words = set().union(*(_content_words(text[g]) for g in ev.gold_keys(q)))
        shared = _content_words(q["question"]) & gold_words
        assert len(shared) <= 2, (q["id"], sorted(shared))


# --- the gate -----------------------------------------------------------------

def test_bm25_does_not_regress_against_baseline(corpus_con, questions):
    baseline = ev.load_baseline()
    assert baseline.get("questions_digest") == ev.questions_digest(questions), (
        "eval/questions.jsonl changed since the baseline was written: run "
        "`python -m scripts.eval_retrieval --db <catalog> --modes bm25 --write-baseline`"
    )
    current = ev.evaluate(ev.in_process_retriever(corpus_con), questions, ["bm25"],
                          limit=baseline["limit"], ks=baseline["ks"])
    problems = ev.compare(current, baseline)
    assert not problems, "\n".join(problems)


def test_gate_catches_a_broken_retriever(corpus_con, questions):
    """The same gate, fed a retriever that ranks the worst chunks first, fails."""
    good = ev.in_process_retriever(corpus_con)

    def reversed_retriever(question: str, mode: str, limit: int):
        return list(reversed(good(question, mode, 20)))[:limit]

    baseline = ev.load_baseline()
    current = ev.evaluate(reversed_retriever, questions, ["bm25"],
                          limit=baseline["limit"], ks=baseline["ks"])
    assert any(p.startswith("bm25 hit@1") for p in ev.compare(current, baseline))
