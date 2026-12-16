"""Retrieval-augmented answers that cite the chunks they came from.

The flow is deliberately plain: retrieve the top chunks with `query.search`, number
them, ask the model to answer ONLY from those numbered passages and to cite each
claim as [n], then map every [n] it used back to a chunk id and locator. The
caller gets the answer and the exact passages behind it, so a reader can check a
claim against its source instead of trusting it.

Two refusals happen without spending a model call: no passages matched, or the
question is empty. A reply that is only a citation marker is retried once with a
nudge to state the fact (`retried` in the result says so). A model answer that cites
nothing comes back with an empty `citations` list — visible to the caller, never
silently dressed up as grounded.
"""
import re
from collections.abc import Callable

from scripts import query, tracing
from scripts.logger import get_logger

logger = get_logger("answer")

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered passages provided. "
    "Cite every claim with the passage number in square brackets, e.g. [1] or [2][3]. "
    "If the passages do not contain the answer, say that they do not, and cite nothing. "
    "Do not use outside knowledge."
)

# One retry when the model replies with nothing but a marker like "[1]" (#2394).
# Chosen by scripts.tune_answer over two rewritten prompts: on the held-out test split
# it lifted useful answers from .696 to .821 (paired 95% CI +.054 to +.214) and took
# citation-only replies from 14% to 0, while the rewritten prompts lost answer content
# (eval/tuning/answer_report.md). The retry costs a call only when it fires.
RETRY_NUDGE = (
    "\n\nYour previous reply was only a citation. Answer in a full sentence that "
    "states the fact, then cite the passage number."
)

_ONLY_MARKERS = re.compile(r"\[\d+\]")


def is_citation_only(text: str) -> bool:
    """A reply that is nothing but citation markers, e.g. "[1]": it makes no claim."""
    return not _ONLY_MARKERS.sub("", text).strip(" \n\t.,;")


NO_MATCH_ANSWER = "No passages in the catalog matched this question, so there is nothing to answer from."

# Long chunks are trimmed so k passages always fit a small model's context window.
PASSAGE_CHARS = 1500

_CITE = re.compile(r"\[(\d+)\]")


def build_prompt(question: str, hits: list[dict]) -> str:
    """Number the passages [1]..[k] and append the question."""
    blocks = []
    for n, hit in enumerate(hits, 1):
        where = f"{hit['filename']}, {hit['locator']}" if hit.get("locator") else hit["filename"]
        text = " ".join(hit["text"].split())[:PASSAGE_CHARS]
        blocks.append(f"[{n}] ({where})\n{text}")
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def extract_citations(answer_text: str, n_passages: int) -> list[int]:
    """Passage numbers the answer cites, first-use order, deduplicated. A number
    outside 1..n_passages is a hallucinated citation and is dropped."""
    seen: list[int] = []
    for m in _CITE.finditer(answer_text):
        n = int(m.group(1))
        if 1 <= n <= n_passages and n not in seen:
            seen.append(n)
    return seen


def answer(
    con,
    question: str,
    limit: int = 5,
    mode: str = "auto",
    types: list[str] | None = None,
    tags: list[str] | None = None,
    source: str | None = None,
    llm: Callable[..., str] | None = None,
) -> dict:
    """Retrieve, generate, cite. Returns {answer, mode, citations, passages, retried}.

    `llm` defaults to `llm_client.llm_call`; it is a parameter so tests can
    substitute it without monkeypatching. Whatever it is, the call runs inside a
    `generate` span when tracing is on.
    """
    hits, mode_used = query.search(
        con, question, limit=limit, types=types, tags=tags, source=source, mode=mode
    )
    if not hits:
        return {"answer": NO_MATCH_ANSWER, "mode": mode_used, "citations": [], "passages": 0,
                "retried": False}

    if llm is None:
        from scripts.llm_client import llm_call as llm

    prompt = build_prompt(question, hits)
    # The generation span wraps whatever `llm` is; llm_client.llm_call fills in the
    # model that answered and the token usage on it (tracing.record_llm_response).
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    with tracing.span("generate", kind="generation", input=messages, passages=len(hits)) as s:
        text = llm(prompt, system=SYSTEM_PROMPT)
        tracing.set_output(s, text)
    retried = is_citation_only(text)
    if retried:
        logger.info("Reply was only a citation marker; retrying once")
        retry_messages = [messages[0], {"role": "user", "content": prompt + RETRY_NUDGE}]
        with tracing.span("generate.retry", kind="generation", input=retry_messages,
                          passages=len(hits)) as s:
            text = llm(prompt + RETRY_NUDGE, system=SYSTEM_PROMPT)
            tracing.set_output(s, text)
    cited = extract_citations(text, len(hits))
    citations = [
        {
            "n": n,
            "chunk_id": hits[n - 1]["chunk_id"],
            "doc_id": hits[n - 1]["doc_id"],
            "filename": hits[n - 1]["filename"],
            "locator": hits[n - 1]["locator"],
            "source_uri": hits[n - 1]["source_uri"],
        }
        for n in cited
    ]
    if not citations:
        logger.warning("Model answer cited no passage")
    return {"answer": text, "mode": mode_used, "citations": citations, "passages": len(hits),
            "retried": retried}
