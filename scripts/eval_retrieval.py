"""Deterministic retrieval evaluation over the frozen question set: no LLM anywhere.

Each item in `eval/questions.jsonl` names its gold chunk(s) by `filename` + `locator`
(the heading or page a chunk came from). Those survive a re-ingest; a `chunk_id`
does not, because document ids hash the source path. Gold labels were written by
reading the corpus, never by running a retriever, so the gate cannot grade itself.

Metrics, per retrieval mode, over the top `--limit` results of each question:

  hit@k     share of questions with at least one gold chunk in the top k
  recall@k  share of each question's gold chunks found in the top k, averaged
  mrr       mean reciprocal rank of the first gold chunk (0 when none is retrieved)

Two ways to get the rankings, same metrics either way:

  --db PATH    in-process, through scripts.query.search (BM25 needs nothing else)
  --url URL    over HTTP against a running service's /search — stdlib only, so CI
               can run it with the runner's bare python3 against the compose stack

    python -m scripts.eval_retrieval --db catalog/librarian.duckdb --modes bm25
    python -m scripts.eval_retrieval --url http://127.0.0.1:8000 --modes vector hybrid --check
    python -m scripts.eval_retrieval --url http://127.0.0.1:8000 --write-baseline

`--check` compares against the committed baseline and exits 1 if any metric dropped
by more than that mode's tolerance (stored in the baseline file). `--write-baseline`
records the current numbers for the modes that ran, keeping the others.
"""
import argparse
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path

from scripts.logger import get_logger

logger = get_logger("eval_retrieval")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS = PROJECT_ROOT / "eval" / "questions.jsonl"
DEFAULT_BASELINE = PROJECT_ROOT / "eval" / "baseline_retrieval.json"

EVAL_MODES = ("bm25", "vector", "hybrid")
KS = (1, 3, 5)
DEFAULT_LIMIT = 10

# How far a metric may fall below its baseline before --check fails. BM25 is exact
# (same corpus, same DuckDB, same ranking every time), so any drop is a regression.
# Vector and hybrid depend on float output from an embedding model; 0.05 is two
# questions' worth of hit@k on a 40-item set, enough to absorb a rank swap from
# CPU-level numeric drift without hiding a real regression. Recorded in the
# baseline file when it is written, so the gate's tolerance is visible in review.
DEFAULT_TOLERANCE = {"bm25": 0.0, "vector": 0.05, "hybrid": 0.05}

Key = tuple[str, str]  # (filename, locator)


# --- question set -----------------------------------------------------------

def load_questions(path: Path | str = DEFAULT_QUESTIONS) -> list[dict]:
    """Read and validate the question set. Raises ValueError on a malformed item."""
    items: list[dict] = []
    seen: set[str] = set()
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        for field in ("id", "question", "kind", "gold"):
            if field not in item:
                raise ValueError(f"{path}:{lineno}: missing '{field}'")
        if item["id"] in seen:
            raise ValueError(f"{path}:{lineno}: duplicate id {item['id']}")
        if item["kind"] not in ("keyword", "paraphrase"):
            raise ValueError(f"{path}:{lineno}: kind must be keyword|paraphrase")
        if not item["gold"] or not all(g.get("filename") and g.get("locator") for g in item["gold"]):
            raise ValueError(f"{path}:{lineno}: every gold entry needs filename and locator")
        seen.add(item["id"])
        items.append(item)
    return items


def questions_digest(questions: list[dict]) -> str:
    """Hash of what the metrics depend on (id, question, gold), independent of line
    endings and key order — a baseline is only comparable to the set it was made on."""
    canon = [
        {"id": q["id"], "question": q["question"],
         "gold": sorted([g["filename"], g["locator"]] for g in q["gold"])}
        for q in questions
    ]
    return hashlib.sha256(json.dumps(canon, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def gold_keys(item: dict) -> set[Key]:
    return {(g["filename"], g["locator"]) for g in item["gold"]}


# --- metrics (pure) ---------------------------------------------------------

def first_gold_rank(ranked: list[Key], gold: set[Key]) -> int | None:
    """1-based rank of the first gold chunk, or None if none was retrieved."""
    for rank, key in enumerate(ranked, 1):
        if key in gold:
            return rank
    return None


def hit_at_k(ranked: list[Key], gold: set[Key], k: int) -> float:
    return 1.0 if any(key in gold for key in ranked[:k]) else 0.0


def recall_at_k(ranked: list[Key], gold: set[Key], k: int) -> float:
    return len(gold & set(ranked[:k])) / len(gold) if gold else 0.0


def reciprocal_rank(ranked: list[Key], gold: set[Key]) -> float:
    rank = first_gold_rank(ranked, gold)
    return 1.0 / rank if rank else 0.0


def metric_names(ks: Iterable[int] = KS) -> list[str]:
    ks = list(ks)
    return [f"hit@{k}" for k in ks] + [f"recall@{k}" for k in ks if k > 1] + ["mrr"]


def _aggregate(rows: list[dict], ks: Iterable[int]) -> dict[str, float]:
    ks = list(ks)
    n = len(rows)
    if not n:
        return {name: 0.0 for name in metric_names(ks)}
    out: dict[str, float] = {}
    for k in ks:
        out[f"hit@{k}"] = sum(hit_at_k(r["ranked"], r["gold"], k) for r in rows) / n
    for k in ks:
        if k > 1:
            out[f"recall@{k}"] = sum(recall_at_k(r["ranked"], r["gold"], k) for r in rows) / n
    out["mrr"] = sum(reciprocal_rank(r["ranked"], r["gold"]) for r in rows) / n
    return {name: round(value, 4) for name, value in out.items()}


def score(questions: list[dict], ranked_by_id: dict[str, list[Key]],
          ks: Iterable[int] = KS) -> dict:
    """Overall and per-kind metrics, plus each item's first-gold rank."""
    ks = list(ks)
    rows = [
        {"id": q["id"], "kind": q["kind"], "gold": gold_keys(q), "ranked": ranked_by_id[q["id"]]}
        for q in questions
    ]
    return {
        "n": len(rows),
        "overall": _aggregate(rows, ks),
        "by_kind": {
            kind: _aggregate([r for r in rows if r["kind"] == kind], ks)
            for kind in sorted({r["kind"] for r in rows})
        },
        "first_gold_rank": {r["id"]: first_gold_rank(r["ranked"], r["gold"]) for r in rows},
    }


# --- runners ----------------------------------------------------------------

Retriever = Callable[[str, str, int], list[Key]]


def in_process_retriever(con) -> Retriever:
    """Rankings from scripts.query.search on an open catalog connection."""
    from scripts import query  # imported here so the HTTP path needs only the stdlib

    def retrieve(question: str, mode: str, limit: int) -> list[Key]:
        results, _ = query.search(con, question, limit=limit, mode=mode)
        return [(r["filename"], r["locator"]) for r in results]

    return retrieve


def http_retriever(base_url: str, timeout: float = 60.0) -> Retriever:
    """Rankings from a running service's GET /search."""
    def retrieve(question: str, mode: str, limit: int) -> list[Key]:
        params = urllib.parse.urlencode({"q": question, "mode": mode, "limit": limit})
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/search?{params}",
                                    timeout=timeout) as resp:
            body = json.loads(resp.read())
        if body.get("mode") != mode:
            raise RuntimeError(f"asked for mode {mode}, service ran {body.get('mode')}")
        return [(h["filename"], h["locator"]) for h in body["hits"]]

    return retrieve


def evaluate(retrieve: Retriever, questions: list[dict], modes: Iterable[str],
             limit: int = DEFAULT_LIMIT, ks: Iterable[int] = KS) -> dict[str, dict]:
    ks = list(ks)
    out: dict[str, dict] = {}
    for mode in modes:
        ranked = {q["id"]: retrieve(q["question"], mode, limit) for q in questions}
        out[mode] = score(questions, ranked, ks)
    return out


# --- baseline + gate --------------------------------------------------------

def compare(current: dict[str, dict], baseline: dict,
            tolerance: dict[str, float] | None = None) -> list[str]:
    """Regressions of `current` against `baseline`, as human-readable lines. A metric
    regresses when it falls more than the mode's tolerance below its baseline value.
    Empty list = gate passes. Improvements are never failures."""
    tol = {**DEFAULT_TOLERANCE, **baseline.get("tolerance", {}), **(tolerance or {})}
    problems: list[str] = []
    for mode, result in current.items():
        base = baseline.get("modes", {}).get(mode)
        if base is None:
            problems.append(f"{mode}: no baseline recorded (run with --write-baseline)")
            continue
        for name, base_value in base["overall"].items():
            value = result["overall"].get(name)
            if value is None:
                problems.append(f"{mode} {name}: missing from current run")
            elif value < base_value - tol[mode] - 1e-9:
                problems.append(
                    f"{mode} {name}: {value:.4f} < baseline {base_value:.4f} "
                    f"(tolerance {tol[mode]:.2f})"
                )
        lost = [
            f"{qid} rank {base['first_gold_rank'].get(qid)}->{rank}"
            for qid, rank in result["first_gold_rank"].items()
            if _worse(rank, base["first_gold_rank"].get(qid))
        ]
        if problems and lost:
            problems.append(f"{mode} items that got worse: " + ", ".join(lost))
    return problems


def _worse(rank: int | None, base_rank: int | None) -> bool:
    if base_rank is None:
        return False
    return rank is None or rank > base_rank


def load_baseline(path: Path | str = DEFAULT_BASELINE) -> dict:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def updated_baseline(baseline: dict, current: dict[str, dict], questions: list[dict],
                     limit: int, ks: Iterable[int], source: str) -> dict:
    """The baseline with `current`'s modes replaced; other modes are kept only if they
    were measured on the same question set."""
    digest = questions_digest(questions)
    modes = dict(baseline.get("modes", {})) if baseline.get("questions_digest") == digest else {}
    for mode, result in current.items():
        modes[mode] = {"source": source, **result}
    return {
        "questions_digest": digest,
        "n_questions": len(questions),
        "n_paraphrase": sum(q["kind"] == "paraphrase" for q in questions),
        "limit": limit,
        "ks": list(ks),
        "tolerance": {**DEFAULT_TOLERANCE, **baseline.get("tolerance", {})},
        "modes": {m: modes[m] for m in EVAL_MODES if m in modes},
    }


def format_table(results: dict[str, dict]) -> str:
    if not results:
        return "(no modes evaluated)"
    names = list(next(iter(results.values()))["overall"])
    lines = [f"{'mode':<8} {'kind':<11} " + " ".join(f"{n:>9}" for n in names)]
    for mode, r in results.items():
        groups = [("all", r["overall"])] + list(r["by_kind"].items())
        for kind, metrics in groups:
            lines.append(f"{mode:<8} {kind:<11} " + " ".join(f"{metrics[n]:>9.4f}" for n in names))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic retrieval metrics over the frozen question set.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--db", help="Catalog path: evaluate in-process via scripts.query.search")
    src.add_argument("--url", help="Service base URL: evaluate over GET /search")
    parser.add_argument("--modes", nargs="+", choices=EVAL_MODES, default=list(EVAL_MODES))
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Results fetched per question")
    parser.add_argument("--source-note", default=None,
                        help="Free text stored with --write-baseline (what produced the numbers)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="Exit 1 on a regression against the baseline")
    action.add_argument("--write-baseline", action="store_true", help="Record these numbers as the baseline")
    parser.add_argument("--out", default=None, help="Also write the full results JSON here")
    args = parser.parse_args()

    try:
        questions = load_questions(args.questions)
        if args.db:
            from scripts import db
            con = db.connect(args.db, read_only=True)
            retrieve = in_process_retriever(con)
            source = "in-process scripts.query.search"
        else:
            retrieve = http_retriever(args.url)
            source = "HTTP GET /search"
        logger.info(f"Evaluating {len(questions)} questions, modes {args.modes}, via {source}")
        results = evaluate(retrieve, questions, args.modes, args.limit, KS)
        print(format_table(results))
        if args.out:
            Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

        baseline = load_baseline(args.baseline)
        if args.write_baseline:
            note = f"{source}; {args.source_note}" if args.source_note else source
            new = updated_baseline(baseline, results, questions, args.limit, KS, note)
            Path(args.baseline).write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
            logger.info(f"Baseline written: {args.baseline} (modes {list(new['modes'])})")
        elif args.check:
            if baseline.get("questions_digest") != questions_digest(questions):
                print("GATE FAIL: the question set changed since the baseline was written; "
                      "re-run with --write-baseline and commit both.")
                sys.exit(1)
            problems = compare(results, baseline)
            if problems:
                print("GATE FAIL: retrieval regressed against the baseline")
                for p in problems:
                    print("  " + p)
                sys.exit(1)
            print(f"GATE PASS: no metric fell below baseline - tolerance for {args.modes}")
    except SystemExit:
        raise
    except Exception:
        logger.exception("Retrieval evaluation failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
