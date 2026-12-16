"""LLM-judged answer quality (RAGAS) over the frozen question set. Run locally, never in CI.

Two steps, so a GPU judge is only held for the judging:

  collect  For every question in eval/questions.jsonl, POST /answer to a running service
           (the compose stack, where llama3.2:3b generates) and GET /search with the same
           question, mode and limit for the passage texts the model was shown. Checks
           that every passage the answer cites is among them. Writes
           eval/ragas/answers.jsonl.  Stdlib only.

  judge    Score those answers with RAGAS and a judge model behind an OpenAI-compatible
           endpoint (a local Ollama), for three metrics:
             faithfulness                      claims in the answer supported by the passages
             answer_relevancy                  the answer addresses the question
             context_precision_with_reference  useful passages ranked above useless ones
           Writes eval/ragas/report.json (per item + aggregate) and eval/ragas/report.md;
           --write-baseline also writes eval/baseline_ragas.json. Needs requirements-eval.txt.

  report   Re-aggregate an existing report.json without calling the judge (the per-item
           scores are kept as they are).

    python -m scripts.eval_ragas collect --url http://127.0.0.1:8000 --generator-model llama3.2:3b
    python -m scripts.eval_ragas judge [--write-baseline]
    python -m scripts.eval_ragas report [--write-baseline]

Judge configuration is environment-only:
  JUDGE_BASE_URL     OpenAI-compatible base URL of the judge (required)
  JUDGE_MODEL        judge chat model           (default qwen3-16k:14b)
  JUDGE_EMBED_MODEL  embeddings for answer_relevancy (default nomic-embed-text)
  JUDGE_API_KEY      sent as the bearer token; a local Ollama ignores it
  JUDGE_NUM_CTX      the judge's context window in tokens (default 16384)
  JUDGE_REASONING_EFFORT  passed through as reasoning_effort (default none: qwen3's
                     thinking otherwise runs on every call; set empty to omit)

Ollama's OpenAI endpoint silently truncates a prompt longer than the model's window
and reports only the tokens it kept, so every judge call's prompt-token count is
recorded and the report says how close the largest came to JUDGE_NUM_CTX. A call
within 64 tokens of the window is treated as possibly truncated and marks the run.

The scores are a small local judge's opinion on a 40-question hand-labelled set:
indicative, not a benchmark, and deliberately not gated.
"""
import argparse
import asyncio
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from scripts.eval_retrieval import DEFAULT_QUESTIONS, PROJECT_ROOT, load_questions
from scripts.logger import get_logger

logger = get_logger("eval_ragas")

RAGAS_DIR = PROJECT_ROOT / "eval" / "ragas"
DEFAULT_ANSWERS = RAGAS_DIR / "answers.jsonl"
DEFAULT_REPORT = RAGAS_DIR / "report.json"
DEFAULT_REPORT_MD = RAGAS_DIR / "report.md"
DEFAULT_BASELINE = PROJECT_ROOT / "eval" / "baseline_ragas.json"

METRICS = ("faithfulness", "answer_relevancy", "context_precision_with_reference")
TRUNCATION_MARGIN = 64
# RAGAS returns NaN rather than raising when it has nothing to score — e.g.
# faithfulness on an answer that makes no claim (a bare "[1]"). Not a number, so it
# is recorded as unscorable and counted, never averaged in.
NAN_REASON = "NaN: RAGAS could not score this item (e.g. the answer states no claim)"


def unscorable_to_none(items: list[dict]) -> list[dict]:
    """Replace NaN scores with None plus the reason, in place; returns the items."""
    for it in items:
        for name, value in it["scores"].items():
            if value is not None and math.isnan(value):
                it["scores"][name] = None
                it.setdefault("errors", {})[name] = NAN_REASON
    return items


# --- collect ------------------------------------------------------------------

def _post_json(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _get_json(url: str, params: dict, timeout: float) -> dict:
    with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(params)}", timeout=timeout) as resp:
        return json.loads(resp.read())


def citations_consistent(citations: list[dict], hits: list[dict]) -> bool:
    """Every chunk the answer cites must be among the passages /search returns for the
    same request — the check that the contexts we judge against are the ones the
    model actually saw."""
    shown = {h["chunk_id"] for h in hits}
    return all(c["chunk_id"] in shown for c in citations)


def collect(base_url: str, questions: list[dict], mode: str, limit: int,
            generator_model: str, timeout: float = 300.0) -> list[dict]:
    base = base_url.rstrip("/")
    rows = []
    for q in questions:
        t0 = time.monotonic()
        ans = _post_json(f"{base}/answer", {"question": q["question"], "mode": mode,
                                            "limit": limit}, timeout)
        secs = round(time.monotonic() - t0, 2)
        hits = _get_json(f"{base}/search", {"q": q["question"], "mode": mode, "limit": limit},
                         timeout)["hits"]
        consistent = ans["passages"] == len(hits) and citations_consistent(ans["citations"], hits)
        if not consistent:
            logger.warning(f"{q['id']}: /answer citations are not all in /search's passages")
        rows.append({
            "id": q["id"], "kind": q["kind"], "question": q["question"],
            "reference": q["reference"], "gold": q["gold"],
            "answer": ans["answer"], "mode": ans["mode"], "generator_model": generator_model,
            "answer_seconds": secs,
            "citations": [{"filename": c["filename"], "locator": c["locator"]}
                          for c in ans["citations"]],
            "contexts": [h["text"] for h in hits],
            "context_keys": [{"filename": h["filename"], "locator": h["locator"]} for h in hits],
            "contexts_consistent": consistent,
        })
        logger.info(f"{q['id']} answered in {secs}s, {len(ans['citations'])} citation(s)")
    return rows


# --- aggregation (pure) -------------------------------------------------------

def aggregate(items: list[dict], metrics: tuple[str, ...] = METRICS) -> dict:
    """Mean of each metric over the items that scored (a judge failure is None and is
    counted, not imputed), overall and per question kind."""
    def summarise(rows: list[dict]) -> dict:
        out = {}
        for m in metrics:
            vals = [r["scores"][m] for r in rows if r["scores"].get(m) is not None]
            out[m] = {"mean": round(statistics.fmean(vals), 4) if vals else None,
                      "n_scored": len(vals), "n_unscored": len(rows) - len(vals)}
        return out
    kinds = sorted({r["kind"] for r in items})
    return {"overall": summarise(items),
            "by_kind": {k: summarise([r for r in items if r["kind"] == k]) for k in kinds}}


def token_summary(calls: list[dict], num_ctx: int) -> dict:
    chat = [c for c in calls if c["kind"] == "chat"]
    prompt = [c["prompt_tokens"] for c in chat if c.get("prompt_tokens") is not None]
    return {
        "chat_calls": len(chat),
        "embedding_calls": sum(c["kind"] == "embeddings" for c in calls),
        "max_prompt_tokens": max(prompt) if prompt else None,
        "mean_prompt_tokens": round(statistics.fmean(prompt), 1) if prompt else None,
        "num_ctx": num_ctx,
        "possibly_truncated_calls": sum(p >= num_ctx - TRUNCATION_MARGIN for p in prompt),
        "think_tag_in_content": sum(c.get("think_tag", False) for c in chat),
        "calls_with_reasoning": sum(c.get("reasoning_chars", 0) > 0 for c in chat),
    }


# --- judge --------------------------------------------------------------------

def _usage_recorder(calls: list[dict]):
    """httpx response hook: note each judge call's prompt tokens and whether thinking
    leaked into the content (or ran at all)."""
    async def on_response(response) -> None:
        path = response.request.url.path
        if not (path.endswith("/chat/completions") or path.endswith("/embeddings")):
            return
        await response.aread()
        try:
            body = response.json()
        except ValueError:
            return
        if path.endswith("/embeddings"):
            calls.append({"kind": "embeddings"})
            return
        msg = (body.get("choices") or [{}])[0].get("message") or {}
        calls.append({
            "kind": "chat",
            "prompt_tokens": (body.get("usage") or {}).get("prompt_tokens"),
            "completion_tokens": (body.get("usage") or {}).get("completion_tokens"),
            "think_tag": "<think>" in (msg.get("content") or ""),
            "reasoning_chars": len(msg.get("reasoning") or msg.get("reasoning_content") or ""),
        })
    return on_response


async def _judge_async(rows: list[dict], cfg: dict, calls: list[dict]) -> list[dict]:
    import httpx
    from openai import AsyncOpenAI
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy, ContextPrecisionWithReference, Faithfulness,
    )

    http = httpx.AsyncClient(timeout=600, event_hooks={"response": [_usage_recorder(calls)]})
    client = AsyncOpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], http_client=http)
    model_kwargs = {"temperature": 0.0, "max_tokens": 2048}
    if cfg["reasoning_effort"]:
        model_kwargs["reasoning_effort"] = cfg["reasoning_effort"]
    llm = llm_factory(cfg["model"], provider="openai", client=client, **model_kwargs)
    emb = OpenAIEmbeddings(client=client, model=cfg["embed_model"])
    faith = Faithfulness(llm=llm)
    relevancy = AnswerRelevancy(llm=llm, embeddings=emb)
    precision = ContextPrecisionWithReference(llm=llm)

    async def run(name: str, coro) -> tuple[float | None, str | None]:
        try:
            value = float((await coro).value)
        except Exception as exc:  # a judge that returns unparseable output scores None
            logger.warning(f"{name} failed: {type(exc).__name__}: {str(exc)[:200]}")
            return None, f"{type(exc).__name__}: {str(exc)[:200]}"
        if math.isnan(value):
            logger.warning(f"{name}: {NAN_REASON}")
            return None, NAN_REASON
        return value, None

    items = []
    for r in rows:
        t0 = time.monotonic()
        scores, errors = {}, {}
        for name, coro in (
            ("faithfulness", faith.ascore(user_input=r["question"], response=r["answer"],
                                          retrieved_contexts=r["contexts"])),
            ("answer_relevancy", relevancy.ascore(user_input=r["question"],
                                                  response=r["answer"])),
            ("context_precision_with_reference", precision.ascore(
                user_input=r["question"], reference=r["reference"],
                retrieved_contexts=r["contexts"])),
        ):
            scores[name], err = await run(f"{r['id']} {name}", coro)
            if err:
                errors[name] = err
        items.append({
            "id": r["id"], "kind": r["kind"], "question": r["question"],
            "answer": r["answer"], "citations": r["citations"],
            "context_keys": r["context_keys"], "contexts_consistent": r["contexts_consistent"],
            "scores": scores, "errors": errors,
            "judge_seconds": round(time.monotonic() - t0, 1),
        })
        logger.info(f"{r['id']} judged: " + ", ".join(
            f"{k}={v:.3f}" if v is not None else f"{k}=FAILED" for k, v in scores.items()))
    await http.aclose()
    return items


def judge_config() -> dict:
    base_url = os.environ.get("JUDGE_BASE_URL")
    if not base_url:
        raise RuntimeError("Set JUDGE_BASE_URL to the judge's OpenAI-compatible endpoint.")
    return {
        "base_url": base_url,
        "model": os.environ.get("JUDGE_MODEL", "qwen3-16k:14b"),
        "embed_model": os.environ.get("JUDGE_EMBED_MODEL", "nomic-embed-text"),
        "api_key": os.environ.get("JUDGE_API_KEY") or "not-needed",
        "num_ctx": int(os.environ.get("JUDGE_NUM_CTX", "16384")),
        "reasoning_effort": os.environ.get("JUDGE_REASONING_EFFORT", "none"),
    }


def build_report(items: list[dict], rows: list[dict], cfg: dict, calls: list[dict],
                 seconds: float) -> dict:
    import ragas
    tokens = token_summary(calls, cfg["num_ctx"])
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ragas_version": ragas.__version__,
        "judge_model": cfg["model"],
        "judge_embed_model": cfg["embed_model"],
        "judge_reasoning_effort": cfg["reasoning_effort"] or None,
        "generator_model": rows[0]["generator_model"] if rows else None,
        "retrieval": {"mode": rows[0]["mode"] if rows else None,
                      "passages_per_answer": len(rows[0]["contexts"]) if rows else None},
        "n_items": len(items),
        "contexts_consistent": sum(r["contexts_consistent"] for r in rows),
        "judge_tokens": tokens,
        "valid": tokens["possibly_truncated_calls"] == 0 and tokens["think_tag_in_content"] == 0,
        "judge_seconds": round(seconds, 1),
        "items": items,
    }


_CITATION = re.compile(r"\[\d+\]")


def citation_only(answer: str) -> bool:
    """An answer that is nothing but citation markers, e.g. "[1]": it makes no claim."""
    return not _CITATION.sub("", answer).strip(" \n\t.,;")


def finalize(rep: dict) -> dict:
    """(Re)compute everything derived from the per-item scores: NaN -> unscorable,
    the aggregates, and the count of citation-only answers. Idempotent, so an old
    report can be re-aggregated without calling the judge again."""
    unscorable_to_none(rep["items"])
    rep["answers_citation_only"] = sorted(it["id"] for it in rep["items"]
                                          if citation_only(it["answer"]))
    rep["aggregate"] = aggregate(rep["items"])
    return rep


BASELINE_KEYS = ("generated_at", "ragas_version", "judge_model", "judge_embed_model",
                 "judge_reasoning_effort", "generator_model", "retrieval", "n_items",
                 "answers_citation_only", "aggregate")


def write_outputs(rep: dict, report: str, report_md: str, baseline: str | None) -> None:
    Path(report).parent.mkdir(parents=True, exist_ok=True)
    Path(report).write_text(json.dumps(rep, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    Path(report_md).write_text(report_markdown(rep), encoding="utf-8")
    if baseline:
        base = {k: rep[k] for k in BASELINE_KEYS}
        Path(baseline).write_text(json.dumps(base, indent=2, allow_nan=False) + "\n",
                                  encoding="utf-8")
        logger.info(f"Baseline written: {baseline}")


def report_markdown(rep: dict) -> str:
    agg = rep["aggregate"]
    def cell(d: dict) -> str:
        return "n/a" if d["mean"] is None else f"{d['mean']:.3f} (n={d['n_scored']})"
    lines = [
        "# RAGAS report",
        "",
        f"Generated {rep['generated_at']} by `scripts/eval_ragas.py`. RAGAS {rep['ragas_version']}; "
        f"judge `{rep['judge_model']}` (reasoning_effort={rep['judge_reasoning_effort']}), "
        f"embeddings `{rep['judge_embed_model']}`; answers from `{rep['generator_model']}` via "
        f"`/answer`, {rep['retrieval']['mode']} retrieval, "
        f"{rep['retrieval']['passages_per_answer']} passages each.",
        "",
        f"Indicative only: {len(rep['items'])} labelled questions over a 5-document demo corpus, "
        "scored by one small local judge. Not a benchmark, and not gated in CI.",
        "",
        "| metric | all | keyword | paraphrase |",
        "|---|---|---|---|",
    ]
    for m in METRICS:
        lines.append(f"| {m} | {cell(agg['overall'][m])} | {cell(agg['by_kind']['keyword'][m])} | "
                     f"{cell(agg['by_kind']['paraphrase'][m])} |")
    t = rep["judge_tokens"]
    lines += [
        "",
        f"Judge calls: {t['chat_calls']} chat, {t['embedding_calls']} embedding. Prompt tokens: "
        f"max {t['max_prompt_tokens']}, mean {t['mean_prompt_tokens']}, window {t['num_ctx']}; "
        f"possibly truncated: {t['possibly_truncated_calls']}. `<think>` in content: "
        f"{t['think_tag_in_content']}; calls that reasoned: {t['calls_with_reasoning']}. "
        f"Contexts matching /answer's citations: {rep['contexts_consistent']}/{rep['n_items']}.",
        "",
        f"Answers that are only a citation marker (no claim, so faithfulness cannot be scored and "
        f"is left out of its mean): {len(rep['answers_citation_only'])} "
        f"({', '.join(rep['answers_citation_only']) or 'none'}).",
        "",
        "## Per item",
        "",
        "| id | kind | faithfulness | answer_relevancy | context_precision | cited |",
        "|---|---|---|---|---|---|",
    ]
    def fmt(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.3f}"
    for it in rep["items"]:
        cited = "; ".join(f"{c['filename']} / {c['locator']}" for c in it["citations"]) or "none"
        s = it["scores"]
        lines.append(f"| {it['id']} | {it['kind']} | {fmt(s['faithfulness'])} | "
                     f"{fmt(s['answer_relevancy'])} | "
                     f"{fmt(s['context_precision_with_reference'])} | {cited} |")
    return "\n".join(lines) + "\n"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="RAGAS answer metrics with a local judge (not CI).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="Fetch /answer + /search outputs for every question")
    c.add_argument("--url", required=True, help="Service base URL")
    c.add_argument("--generator-model", required=True,
                   help="The LLM_MODEL the service runs (recorded in the report; /health does not expose it)")
    c.add_argument("--mode", default="hybrid")
    c.add_argument("--limit", type=int, default=5)
    c.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    c.add_argument("--out", default=str(DEFAULT_ANSWERS))
    j = sub.add_parser("judge", help="Score collected answers with RAGAS")
    j.add_argument("--answers", default=str(DEFAULT_ANSWERS))
    j.add_argument("--report", default=str(DEFAULT_REPORT))
    j.add_argument("--report-md", default=str(DEFAULT_REPORT_MD))
    j.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    j.add_argument("--write-baseline", action="store_true")
    r = sub.add_parser("report", help="Re-aggregate an existing report.json (no judge calls)")
    r.add_argument("--report", default=str(DEFAULT_REPORT))
    r.add_argument("--report-md", default=str(DEFAULT_REPORT_MD))
    r.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    r.add_argument("--write-baseline", action="store_true")
    args = parser.parse_args()

    try:
        if args.cmd == "collect":
            rows = collect(args.url, load_questions(args.questions), args.mode, args.limit,
                           args.generator_model)
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            logger.info(f"Wrote {len(rows)} answers to {out} "
                        f"({sum(r['contexts_consistent'] for r in rows)} context-consistent)")
            return

        if args.cmd == "report":
            # json.loads accepts the NaN an older report may hold; finalize removes it.
            rep = finalize(json.loads(Path(args.report).read_text(encoding="utf-8")))
        else:
            cfg = judge_config()
            rows = _read_jsonl(Path(args.answers))
            calls: list[dict] = []
            logger.info(f"Judging {len(rows)} answers with {cfg['model']} "
                        f"(reasoning_effort={cfg['reasoning_effort'] or 'unset'})")
            t0 = time.monotonic()
            items = asyncio.run(_judge_async(rows, cfg, calls))
            rep = finalize(build_report(items, rows, cfg, calls, time.monotonic() - t0))
        write_outputs(rep, args.report, args.report_md,
                      args.baseline if args.write_baseline else None)
        print(json.dumps({"aggregate": rep["aggregate"]["overall"],
                          "judge_tokens": rep["judge_tokens"],
                          "answers_citation_only": rep["answers_citation_only"],
                          "valid": rep["valid"]}, indent=2))
        if not rep["valid"]:
            logger.error("Judge run marked invalid (possible truncation or leaked <think>)")
            sys.exit(1)
    except SystemExit:
        raise
    except Exception:
        logger.exception("RAGAS evaluation failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
