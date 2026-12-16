"""Tune hybrid fusion on the dev split, then score the choice once on the test split.

Hybrid search fuses a BM25 list and a vector list with weighted Reciprocal Rank
Fusion: score = w_bm25 / (k + bm25_rank) + w_vector / (k + vector_rank). This script
searches k and the BM25 weight (the vector weight is fixed at 1, so only the ratio
matters) without re-running any retriever per setting:

  1. retrieve each question's BM25 and vector lists once, `--pool` deep, and cache
     them (the only step that needs the embedding model);
  2. re-fuse the cached lists for every grid point with scripts.query._fuse, the
     same function the service uses, and score each on the DEV questions;
  3. pick the best dev setting (MRR, then hit@1, then the smaller change from the
     current defaults), and only then score it on the TEST questions, with paired
     bootstrap intervals against vector-only and against the current hybrid.

Test numbers are never used to choose: that is what keeps them an honest estimate.

    python -m scripts.tune_fusion --db catalog/librarian.duckdb --out eval/tuning
"""
import argparse
import json
import sys
from pathlib import Path

from scripts import eval_retrieval as ev
from scripts.logger import get_logger

logger = get_logger("tune_fusion")

K_GRID = (1, 5, 10, 20, 40, 60, 100)
W_BM25_GRID = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
DEFAULT_POOL = 40


def collect(con, questions: list[dict], pool: int = DEFAULT_POOL) -> dict[str, dict]:
    """Each question's BM25 and vector candidate lists, trimmed to what fusion needs."""
    from scripts import query

    keep = ("chunk_id", "filename", "locator")
    out = {}
    for q in questions:
        out[q["id"]] = {
            "bm25": [{c: r[c] for c in keep} for r in query._bm25(con, q["question"], pool)],
            "vector": [{c: r[c] for c in keep} for r in query._vector(con, q["question"], pool)],
        }
    return out


def fused_rankings(lists: dict[str, dict], k: float, w_bm25: float,
                   limit: int = ev.DEFAULT_LIMIT) -> dict[str, list[ev.Key]]:
    from scripts.query import _fuse

    return {
        qid: [(r["filename"], r["locator"])
              for r in _fuse(ls["bm25"], ls["vector"], limit, k=k, weights=(w_bm25, 1.0))]
        for qid, ls in lists.items()
    }


def grid_search(lists: dict[str, dict], dev: list[dict],
                ks=K_GRID, weights=W_BM25_GRID) -> list[dict]:
    """Every grid point scored on dev, best first."""
    rows = []
    for k in ks:
        for w in weights:
            res = ev.score(dev, fused_rankings(lists, k, w))
            rows.append({"k": k, "w_bm25": w, **res["overall"]})
    # Ties go to the setting closest to the current default (k=60, w=1): no change
    # without a measured reason.
    rows.sort(key=lambda r: (-r["mrr"], -r["hit@1"], abs(r["w_bm25"] - 1.0), abs(r["k"] - 60)))
    return rows


def evaluate_choice(lists: dict[str, dict], test: list[dict], k: float, w_bm25: float,
                    default_k: float = 60, default_w: float = 1.0) -> dict:
    tuned = ev.score(test, fused_rankings(lists, k, w_bm25))
    current = ev.score(test, fused_rankings(lists, default_k, default_w))
    vector = ev.score(test, fused_rankings(lists, 60, 0.0))
    bm25 = ev.score(test, {qid: [(r["filename"], r["locator"]) for r in ls["bm25"]]
                           for qid, ls in lists.items()})
    out = {"tuned": tuned, "current_hybrid": current, "vector": vector, "bm25": bm25,
           "paired": {}}
    for other in ("vector", "current_hybrid"):
        for m in ("mrr", "hit@1"):
            out["paired"][f"tuned - {other} {m}"] = ev.paired_bootstrap(
                ev.per_question(test, out[other]["first_gold_rank"], m),
                ev.per_question(test, tuned["first_gold_rank"], m))
    return out


def _md(report: dict) -> str:
    c = report["chosen"]
    t = report["test"]
    lines = [
        "# Hybrid fusion tuning",
        "",
        f"Grid: k in {list(K_GRID)}, BM25 weight in {list(W_BM25_GRID)} (vector weight 1). "
        f"Chosen on {report['n_dev']} dev questions, scored once on {report['n_test']} test questions.",
        "",
        f"**Chosen: k = {c['k']}, BM25 weight = {c['w_bm25']}** (dev MRR {c['mrr']:.4f}).",
        "",
        "## Top dev settings",
        "",
        "| k | w_bm25 | hit@1 | hit@3 | hit@5 | MRR |",
        "|---|---|---|---|---|---|",
    ]
    for r in report["dev_grid"][:10]:
        lines.append(f"| {r['k']} | {r['w_bm25']} | {r['hit@1']:.3f} | {r['hit@3']:.3f} | "
                     f"{r['hit@5']:.3f} | {r['mrr']:.4f} |")
    lines += ["", "## Test split (held out)", "",
              "| retriever | hit@1 | hit@3 | MRR | MRR 95% CI | paraphrase MRR |",
              "|---|---|---|---|---|---|"]
    for name in ("bm25", "vector", "current_hybrid", "tuned"):
        r = t[name]
        lines.append(f"| {name} | {r['overall']['hit@1']:.3f} | {r['overall']['hit@3']:.3f} | "
                     f"{r['overall']['mrr']:.4f} | {r['ci95']['mrr'][0]:.3f}-{r['ci95']['mrr'][1]:.3f} | "
                     f"{r['by_kind'].get('paraphrase', {}).get('mrr', 0):.4f} |")
    lines += ["", "Paired bootstrap on the test questions (positive = tuned is better):", ""]
    for name, r in t["paired"].items():
        lines.append(f"- {name}: {r['diff']:+.4f}, 95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}], "
                     f"P(not better) = {r['p_b_not_better']:.3f}")
    lines += ["", f"Source: {report['source']}", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune hybrid RRF on dev, report on test.")
    parser.add_argument("--db", help="Catalog with embeddings (needed unless --cache exists)")
    parser.add_argument("--questions", default=str(ev.DEFAULT_QUESTIONS))
    parser.add_argument("--pool", type=int, default=DEFAULT_POOL)
    parser.add_argument("--cache", default=None, help="Candidate-list cache (JSON); reused if present")
    parser.add_argument("--out", default=None, help="Directory for fusion_report.{json,md}")
    parser.add_argument("--source-note", default="", help="What produced the vectors")
    args = parser.parse_args()
    try:
        questions = ev.load_questions(args.questions)
        cache = Path(args.cache) if args.cache else None
        if cache and cache.exists():
            lists = json.loads(cache.read_text(encoding="utf-8"))
        else:
            if not args.db:
                parser.error("--db is required to build the candidate lists")
            from scripts import db
            lists = collect(db.connect(args.db, read_only=True), questions, args.pool)
            if cache:
                cache.write_text(json.dumps(lists) + "\n", encoding="utf-8")
        dev = ev.select_split(questions, "dev")
        test = ev.select_split(questions, "test")
        grid = grid_search(lists, dev)
        chosen = grid[0]
        report = {
            "questions_digest": ev.questions_digest(questions),
            "n_dev": len(dev), "n_test": len(test), "pool": args.pool,
            "source": args.source_note or "in-process scripts.query retrievers",
            "chosen": chosen, "dev_grid": grid,
            "test": evaluate_choice(lists, test, chosen["k"], chosen["w_bm25"]),
        }
        md = _md(report)
        print(md)
        if args.out:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "fusion_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            (out / "fusion_report.md").write_text(md, encoding="utf-8")
            logger.info(f"Report written to {out}")
    except SystemExit:
        raise
    except Exception:
        logger.exception("Fusion tuning failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
