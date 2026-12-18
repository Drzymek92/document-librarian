"""Tune /answer generation on the dev split, then score the choice once on test.

Generation quality is scored here WITHOUT an LLM judge, from the gold labels:

  citation_only  the reply is nothing but markers like "[1]" (#2394)
  cites_gold     at least one cited passage is a gold chunk for the question
  false_refusal  no citation and a "the passages do not say" reply, on a question
                 the corpus answers (every question in the set is answerable)
  ref_recall     share of the reference answer's content words found in the reply
  useful         not citation-only AND cites gold AND ref_recall >= 0.5 — the
                 objective, fixed before any variant was run

Variants: system prompt x passages per answer, each with and without one retry of a
citation-only reply (the retry costs a call only when it fires, so both policies
come out of one pass). Retrieval is cached per question and shared by all variants,
so only generation differs. RAGAS is then run once on the chosen setting, not
inside this loop: a 14B judge is too slow and too noisy to rank variants with.

    python -m scripts.tune_answer --db catalog/librarian.duckdb --out eval/tuning
"""
import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

from scripts import answer, eval_retrieval as ev
from scripts.logger import get_logger

logger = get_logger("tune_answer")

# Candidate prompts. answer.SYSTEM_PROMPT is the one /answer uses; tuning decides
# whether it changes (it did not: see eval/tuning/answer_report.md).
SENTENCE_PROMPT = (
    "Answer the question using ONLY the numbered passages. Write one or two complete "
    "sentences that state the answer in your own words, and put the passage number in "
    "square brackets right after the claim it supports, e.g. \"Audit logs are kept for "
    "one year [2].\" Never reply with only a citation. If the passages do not contain "
    "the answer, say so plainly and cite nothing. Do not use outside knowledge."
)
PROMPT_EXAMPLE = (
    "Example.\nPassages:\n[1] (refunds.md, Timing)\nRefunds are issued within 14 days "
    "of a return.\n[2] (shipping.md, Couriers)\nParcels ship with two couriers.\n"
    "Question: How fast do I get my money back after sending something back?\n"
    "Answer: You get your refund within 14 days of the return [1]."
)
PROMPTS = {
    "current": answer.SYSTEM_PROMPT,
    "sentence": SENTENCE_PROMPT,
    "sentence_example": SENTENCE_PROMPT + "\n\n" + PROMPT_EXAMPLE,
}
LIMITS = (3, 5)
USEFUL_RECALL = 0.5

_CITE = re.compile(r"\[\d+\]")
_REFUSAL = re.compile(
    r"(do(es)?\s*n[o']t|cannot|can't)\s+(contain|mention|say|include|provide|answer|find)"
    r"|not (in|covered by|mentioned in) the passages", re.I)
_STOP = set("""a an and are as at be been by can do does for from has have how i if in is it
its of on or that the their them they this to was we what when where which who why will with
you your our us after before than then there these those not no""".split())


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 1}


def item_scores(item: dict, text: str, cited_keys: list[ev.Key]) -> dict:
    body = _CITE.sub("", text)
    ref = content_words(item.get("reference", ""))
    recall = len(ref & content_words(body)) / len(ref) if ref else 0.0
    c_only = answer.is_citation_only(text)
    gold = bool(set(cited_keys) & ev.gold_keys(item))
    return {
        "citation_only": float(c_only),
        "cites_gold": float(gold),
        "false_refusal": float(not cited_keys and bool(_REFUSAL.search(text))),
        "ref_recall": round(recall, 4),
        "useful": float(not c_only and gold and recall >= USEFUL_RECALL),
    }


METRICS = ("useful", "citation_only", "cites_gold", "false_refusal", "ref_recall")


def collect_hits(con, questions: list[dict], limit: int = max(LIMITS)) -> dict[str, list[dict]]:
    from scripts import query

    keep = ("chunk_id", "doc_id", "filename", "locator", "source_uri", "text")
    return {q["id"]: [{c: h[c] for c in keep}
                      for h in query.search(con, q["question"], limit=limit, mode="hybrid")[0]]
            for q in questions}


def run_variant(questions: list[dict], hits: dict[str, list[dict]], system: str, limit: int,
                llm: Callable[..., str]) -> list[dict]:
    """One pass; each row carries the first reply and, if it was citation-only, the retry."""
    rows = []
    for q in questions:
        passages = hits[q["id"]][:limit]
        prompt = answer.build_prompt(q["question"], passages)
        first = llm(prompt, system=system)
        retry = (llm(prompt + answer.RETRY_NUDGE, system=system)
                 if answer.is_citation_only(first) else None)
        rows.append({"id": q["id"], "first": first, "retry": retry})
    return rows


def score_rows(questions: list[dict], hits: dict[str, list[dict]], rows: list[dict],
               limit: int, use_retry: bool) -> dict:
    by_id = {q["id"]: q for q in questions}
    per = {}
    for r in rows:
        text = r["retry"] if use_retry and r["retry"] is not None else r["first"]
        passages = hits[r["id"]][:limit]
        cited = [(passages[n - 1]["filename"], passages[n - 1]["locator"])
                 for n in answer.extract_citations(text, len(passages))]
        per[r["id"]] = item_scores(by_id[r["id"]], text, cited)
    vals = list(per.values())
    n = len(vals) or 1
    return {
        "n": len(vals),
        "overall": {m: round(sum(v[m] for v in vals) / n, 4) for m in METRICS},
        "ci95": {"useful": list(ev.bootstrap_ci([v["useful"] for v in vals]))},
        "retries_fired": sum(r["retry"] is not None for r in rows),
        "per_item": per,
    }


def search(questions, hits, llm, prompts=PROMPTS, limits=LIMITS) -> list[dict]:
    out = []
    for name, system in prompts.items():
        for limit in limits:
            rows = run_variant(questions, hits, system, limit, llm)
            for use_retry in (False, True):
                res = score_rows(questions, hits, rows, limit, use_retry)
                out.append({"prompt": name, "limit": limit, "retry": use_retry, **res,
                            "rows": rows})
            logger.info(f"variant {name} limit {limit} done")
    # Objective fixed up front: useful, then ref_recall; ties go to fewer calls
    # (no retry) and fewer passages.
    out.sort(key=lambda r: (-r["overall"]["useful"], -r["overall"]["ref_recall"],
                            r["retry"], r["limit"]))
    return out


def _md(rep: dict) -> str:
    c = rep["chosen"]
    lines = ["# /answer generation tuning", "",
             f"Answer model `{rep['model']}`, temperature 0; retrieval: tuned hybrid, cached per question. "
             f"Chosen on {rep['n_dev']} dev questions, scored once on {rep['n_test']} test questions. "
             f"Objective: share of `useful` answers (not citation-only, cites a gold passage, "
             f"covers >= {USEFUL_RECALL:.0%} of the reference's content words).", "",
             f"**Chosen: prompt `{c['prompt']}`, {c['limit']} passages, retry {'on' if c['retry'] else 'off'}.**",
             "", "## Dev", "",
             "| prompt | passages | retry | useful | citation-only | cites gold | false refusal | ref recall |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rep["dev"]:
        o = r["overall"]
        lines.append(f"| {r['prompt']} | {r['limit']} | {'on' if r['retry'] else 'off'} | {o['useful']:.3f} | "
                     f"{o['citation_only']:.3f} | {o['cites_gold']:.3f} | {o['false_refusal']:.3f} | "
                     f"{o['ref_recall']:.3f} |")
    lines += ["", "## Test split (held out)", "",
              "| setting | useful | 95% CI | citation-only | cites gold | false refusal | ref recall |",
              "|---|---|---|---|---|---|---|"]
    for name in ("current", "chosen"):
        r = rep["test"][name]
        o = r["overall"]
        lines.append(f"| {name} | {o['useful']:.3f} | {r['ci95']['useful'][0]:.3f}-{r['ci95']['useful'][1]:.3f} | "
                     f"{o['citation_only']:.3f} | {o['cites_gold']:.3f} | {o['false_refusal']:.3f} | "
                     f"{o['ref_recall']:.3f} |")
    p = rep["test"]["paired_useful"]
    lines += ["", f"Paired bootstrap, chosen - current, `useful`: {p['diff']:+.4f}, 95% CI "
              f"[{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}], P(not better) = {p['p_b_not_better']:.3f}.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune /answer generation on dev, report on test.")
    parser.add_argument("--db", required=True, help="Catalog with embeddings")
    parser.add_argument("--questions", default=str(ev.DEFAULT_QUESTIONS))
    parser.add_argument("--model", default=None, help="Answer model (default env LLM_MODEL)")
    parser.add_argument("--out", default=None, help="Directory for answer_report.{json,md}")
    args = parser.parse_args()
    try:
        import os
        from scripts import db
        from scripts.llm_client import llm_call

        model = args.model or os.environ.get("LLM_MODEL", "")

        def llm(prompt: str, system: str) -> str:
            return llm_call(prompt, system=system, model=model or None)

        questions = ev.load_questions(args.questions)
        con = db.connect(args.db, read_only=True)
        hits = collect_hits(con, questions)
        dev, test = ev.select_split(questions, "dev"), ev.select_split(questions, "test")
        grid = search(dev, hits, llm)
        c = grid[0]
        current_rows = run_variant(test, hits, PROMPTS["current"], 5, llm)
        chosen_rows = run_variant(test, hits, PROMPTS[c["prompt"]], c["limit"], llm)
        cur = score_rows(test, hits, current_rows, 5, False)
        cho = score_rows(test, hits, chosen_rows, c["limit"], c["retry"])
        ids = [q["id"] for q in test]
        rep = {
            "questions_digest": ev.questions_digest(questions), "model": model,
            "n_dev": len(dev), "n_test": len(test),
            "chosen": {k: c[k] for k in ("prompt", "limit", "retry")},
            "dev": [{k: v for k, v in r.items() if k not in ("rows", "per_item")} for r in grid],
            "test": {
                "current": cur, "chosen": cho,
                "paired_useful": ev.paired_bootstrap([cur["per_item"][i]["useful"] for i in ids],
                                                     [cho["per_item"][i]["useful"] for i in ids]),
                "answers": {"current": current_rows, "chosen": chosen_rows},
            },
        }
        md = _md(rep)
        print(md)
        if args.out:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "answer_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
            (out / "answer_report.md").write_text(md, encoding="utf-8")
    except SystemExit:
        raise
    except Exception:
        logger.exception("Answer tuning failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
