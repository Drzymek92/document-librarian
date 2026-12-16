"""The fusion tuner: grid order, the dev/test discipline, and the report shape."""
from scripts import eval_retrieval as ev, tune_fusion as tf

A, B, C = ("a.md", "A"), ("b.md", "B"), ("c.md", "C")


def _row(key):
    return {"chunk_id": key[0], "filename": key[0], "locator": key[1]}


def _setup():
    # BM25 is wrong on every question (it ranks C first); the vector is right.
    questions = [
        {"id": f"q{i}", "kind": "paraphrase", "split": "dev" if i % 2 else "test",
         "question": "?", "gold": [{"filename": A[0], "locator": A[1]}]}
        for i in range(10)
    ]
    lists = {q["id"]: {"bm25": [_row(C)], "vector": [_row(A), _row(B), _row(C)]}
             for q in questions}
    return questions, lists


def test_grid_prefers_settings_that_keep_the_correct_vector_hit_first():
    questions, lists = _setup()
    grid = tf.grid_search(lists, ev.select_split(questions, "dev"), ks=(1, 60), weights=(0.0, 1.0))
    assert grid[0]["mrr"] == 1.0
    assert grid[-1]["mrr"] < 1.0  # equal weights let BM25's wrong top hit through somewhere
    # ties resolve towards the current default (w=1, k=60) only among equal scores
    assert all(r["mrr"] <= grid[0]["mrr"] for r in grid)


def test_evaluate_choice_scores_only_the_test_questions():
    questions, lists = _setup()
    test = ev.select_split(questions, "test")
    out = tf.evaluate_choice(lists, test, k=1, w_bm25=0.0)
    assert out["tuned"]["n"] == len(test) == 5
    assert set(out["tuned"]["first_gold_rank"]) == {q["id"] for q in test}
    assert out["tuned"]["overall"]["mrr"] == 1.0
    assert out["paired"]["tuned - vector mrr"]["diff"] == 0.0
    assert "tuned - current_hybrid mrr" in out["paired"]


def test_fused_rankings_use_the_service_fusion():
    _, lists = _setup()
    ranked = tf.fused_rankings({"q": lists["q0"]}, k=60, w_bm25=0.0)
    assert ranked["q"] == [A, B, C]
