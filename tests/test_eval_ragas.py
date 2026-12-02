"""The pure parts of the local RAGAS runner. RAGAS itself is not installed in CI
(requirements-eval.txt is local-only), so nothing here imports it."""
import json
from pathlib import Path

from scripts import eval_ragas as er

ROOT = Path(__file__).resolve().parents[1]


def test_citations_consistent_requires_every_cited_chunk_among_the_hits():
    hits = [{"chunk_id": "a-1"}, {"chunk_id": "b-2"}]
    assert er.citations_consistent([{"chunk_id": "b-2"}], hits)
    assert er.citations_consistent([], hits)
    assert not er.citations_consistent([{"chunk_id": "c-3"}], hits)


def test_aggregate_counts_failures_instead_of_imputing_them():
    items = [
        {"kind": "keyword", "scores": {"faithfulness": 1.0}},
        {"kind": "paraphrase", "scores": {"faithfulness": 0.5}},
        {"kind": "paraphrase", "scores": {"faithfulness": None}},
    ]
    agg = er.aggregate(items, metrics=("faithfulness",))
    assert agg["overall"]["faithfulness"] == {"mean": 0.75, "n_scored": 2, "n_unscored": 1}
    assert agg["by_kind"]["paraphrase"]["faithfulness"]["n_unscored"] == 1


def test_finalize_turns_nan_into_counted_unscorable_items():
    """RAGAS returns NaN for an answer with no claim; it must not poison the mean."""
    rep = {"items": [
        {"kind": "keyword", "answer": "[1]", "scores": {m: float("nan") if m == "faithfulness" else 0.5
                                                         for m in er.METRICS}},
        {"kind": "keyword", "answer": "Audit logs are kept one year [1].",
         "scores": {m: 1.0 for m in er.METRICS}, "id": "q01"},
    ]}
    rep["items"][0]["id"] = "q99"
    er.finalize(rep)
    faith = rep["aggregate"]["overall"]["faithfulness"]
    assert faith == {"mean": 1.0, "n_scored": 1, "n_unscored": 1}
    assert rep["items"][0]["errors"]["faithfulness"] == er.NAN_REASON
    assert rep["answers_citation_only"] == ["q99"]
    assert er.citation_only(" [1][2]. ") and not er.citation_only("No [1]")


def test_token_summary_flags_prompts_at_the_window_edge():
    calls = [
        {"kind": "chat", "prompt_tokens": 900, "reasoning_chars": 0},
        {"kind": "chat", "prompt_tokens": 4090, "reasoning_chars": 12, "think_tag": True},
        {"kind": "embeddings"},
    ]
    s = er.token_summary(calls, num_ctx=4096)
    assert s["max_prompt_tokens"] == 4090
    assert s["possibly_truncated_calls"] == 1
    assert s["think_tag_in_content"] == 1 and s["calls_with_reasoning"] == 1
    assert s["embedding_calls"] == 1


def test_committed_report_matches_the_question_set():
    """The committed report scores every frozen question exactly once."""
    report = json.loads((ROOT / "eval" / "ragas" / "report.json").read_text(encoding="utf-8"))
    ids = [json.loads(line)["id"] for line in
           (ROOT / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert sorted(it["id"] for it in report["items"]) == sorted(ids)
    assert report["valid"] is True
    assert set(report["aggregate"]["overall"]) == set(er.METRICS)
