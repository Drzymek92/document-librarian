"""The generation tuner's scoring, retry accounting and variant ranking (no real LLM)."""
from scripts import answer, eval_retrieval as ev, tune_answer as ta

GOLD = {"filename": "a.md", "locator": "A"}
Q = {"id": "q1", "kind": "keyword", "split": "dev", "question": "How long are logs kept?",
     "gold": [GOLD], "reference": "Audit logs are kept for one year."}
HITS = {"q1": [
    {"chunk_id": "a-0", "doc_id": "a", "filename": "a.md", "locator": "A", "source_uri": "a",
     "text": "Audit logs are kept for one year."},
    {"chunk_id": "b-0", "doc_id": "b", "filename": "b.md", "locator": "B", "source_uri": "b",
     "text": "Backups expire after 35 days."},
]}


def test_item_scores():
    good = ta.item_scores(Q, "Audit logs are kept for one year [1].", [("a.md", "A")])
    assert good == {"citation_only": 0.0, "cites_gold": 1.0, "false_refusal": 0.0,
                    "ref_recall": 1.0, "useful": 1.0}
    only = ta.item_scores(Q, "[1]", [("a.md", "A")])
    assert only["citation_only"] == 1.0 and only["useful"] == 0.0
    wrong = ta.item_scores(Q, "Backups expire after 35 days [2].", [("b.md", "B")])
    assert wrong["cites_gold"] == 0.0 and wrong["useful"] == 0.0
    refused = ta.item_scores(Q, "The passages do not contain the answer.", [])
    assert refused["false_refusal"] == 1.0


def test_retry_fires_only_on_citation_only_and_is_scored_separately():
    calls = []

    def llm(prompt, system):
        calls.append(prompt)
        return "Audit logs are kept for one year [1]." if answer.RETRY_NUDGE in prompt else "[1]"

    rows = ta.run_variant([Q], HITS, "sys", 2, llm)
    assert len(calls) == 2 and rows[0]["retry"] is not None
    assert ta.score_rows([Q], HITS, rows, 2, use_retry=False)["overall"]["useful"] == 0.0
    on = ta.score_rows([Q], HITS, rows, 2, use_retry=True)
    assert on["overall"]["useful"] == 1.0 and on["retries_fired"] == 1


def test_search_ranks_by_useful_then_prefers_fewer_calls_and_passages():
    def llm(prompt, system):
        if system == "bad" and answer.RETRY_NUDGE not in prompt:
            return "[1]"
        return "Audit logs are kept for one year [1]."

    grid = ta.search([Q], HITS, llm, prompts={"bad": "bad", "good": "good"}, limits=(1, 2))
    best = grid[0]
    assert (best["prompt"], best["limit"], best["retry"]) == ("good", 1, False)
    bad_retry = [r for r in grid if r["prompt"] == "bad" and r["retry"]]
    assert all(r["overall"]["useful"] == 1.0 for r in bad_retry)  # the retry rescued it


def test_every_question_has_a_reference_for_ref_recall():
    assert all(q.get("reference") for q in ev.load_questions())
