# Hybrid fusion tuning

Grid: k in [1, 5, 10, 20, 40, 60, 100], BM25 weight in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0] (vector weight 1). Chosen on 60 dev questions, scored once on 56 test questions.

**Chosen: k = 1, BM25 weight = 0.3** (dev MRR 0.9078).

## Top dev settings

| k | w_bm25 | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|---|
| 1 | 0.3 | 0.850 | 0.967 | 0.983 | 0.9078 |
| 1 | 0.2 | 0.850 | 0.950 | 0.983 | 0.9066 |
| 1 | 0.1 | 0.850 | 0.950 | 0.983 | 0.9057 |
| 60 | 0.0 | 0.850 | 0.950 | 0.967 | 0.9057 |
| 40 | 0.0 | 0.850 | 0.950 | 0.967 | 0.9057 |
| 20 | 0.0 | 0.850 | 0.950 | 0.967 | 0.9057 |
| 100 | 0.0 | 0.850 | 0.950 | 0.967 | 0.9057 |
| 10 | 0.0 | 0.850 | 0.950 | 0.967 | 0.9057 |
| 5 | 0.0 | 0.850 | 0.950 | 0.967 | 0.9057 |
| 1 | 0.0 | 0.850 | 0.950 | 0.967 | 0.9057 |

## Test split (held out)

| retriever | hit@1 | hit@3 | MRR | MRR 95% CI | paraphrase MRR |
|---|---|---|---|---|---|
| bm25 | 0.589 | 0.768 | 0.6844 | 0.576-0.785 | 0.4708 |
| vector | 0.750 | 0.929 | 0.8478 | 0.772-0.917 | 0.7715 |
| current_hybrid | 0.696 | 0.946 | 0.8199 | 0.744-0.890 | 0.7139 |
| tuned | 0.750 | 0.946 | 0.8512 | 0.780-0.920 | 0.7778 |

Paired bootstrap on the test questions (positive = tuned is better):

- tuned - vector mrr: +0.0034, 95% CI [-0.0055, +0.0152], P(not better) = 0.283
- tuned - vector hit@1: +0.0000, 95% CI [+0.0000, +0.0000], P(not better) = 1.000
- tuned - current_hybrid mrr: +0.0312, 95% CI [-0.0283, +0.0938], P(not better) = 0.161
- tuned - current_hybrid hit@1: +0.0536, 95% CI [-0.0357, +0.1607], P(not better) = 0.201

Source: in-process retrievers on demo/corpus; nomic-embed-text via Ollama on the lab GPU, DuckDB vector store; pool 40
