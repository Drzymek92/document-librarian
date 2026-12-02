# RAGAS report

Generated 2026-12-02T12:29:25Z by `scripts/eval_ragas.py`. RAGAS 0.4.4; judge `qwen3-16k:14b` (reasoning_effort=none), embeddings `nomic-embed-text`; answers from `llama3.2:3b` via `/answer`, hybrid retrieval, 5 passages each.

Indicative only: 40 hand-labelled questions over a 5-document demo corpus, scored by one small local judge. Not a benchmark, and not gated in CI.

| metric | all | keyword | paraphrase |
|---|---|---|---|
| faithfulness | 0.842 (n=36) | 0.979 (n=16) | 0.733 (n=20) |
| answer_relevancy | 0.648 (n=40) | 0.810 (n=18) | 0.514 (n=22) |
| context_precision_with_reference | 0.747 (n=40) | 1.000 (n=18) | 0.539 (n=22) |

Judge calls: 396 chat, 80 embedding. Prompt tokens: max 1432, mean 975.7, window 16384; possibly truncated: 0. `<think>` in content: 0; calls that reasoned: 0. Contexts matching /answer's citations: 40/40.

Answers that are only a citation marker (no claim, so faithfulness cannot be scored and is left out of its mean): 4 (q14, q20, q22, q33).

## Per item

| id | kind | faithfulness | answer_relevancy | context_precision | cited |
|---|---|---|---|---|---|
| q01 | keyword | 1.000 | 0.926 | 1.000 | data-retention.md / Retention periods |
| q02 | paraphrase | 0.500 | 0.616 | 0.250 | data-retention.md / Retention periods |
| q03 | keyword | 1.000 | 0.852 | 1.000 | data-retention.md / Retention periods |
| q04 | paraphrase | 1.000 | 0.696 | 0.500 | data-retention.md / Retention periods |
| q05 | keyword | 1.000 | 0.931 | 1.000 | data-retention.md / Deletion requests |
| q06 | paraphrase | 1.000 | 0.595 | 0.500 | data-retention.md / Deletion requests |
| q07 | paraphrase | 0.800 | 0.690 | 1.000 | data-retention.md / Deletion requests |
| q08 | paraphrase | 1.000 | 0.000 | 0.000 | none |
| q09 | keyword | 1.000 | 1.000 | 1.000 | data-retention.md / Exceptions |
| q10 | keyword | 1.000 | 0.848 | 1.000 | incident-runbook.md / Severity levels |
| q11 | paraphrase | 0.500 | 0.420 | 0.333 | incident-runbook.md / Severity levels |
| q12 | paraphrase | 0.667 | 0.580 | 0.500 | incident-runbook.md / Severity levels |
| q13 | keyword | 1.000 | 0.729 | 1.000 | incident-runbook.md / Database failover |
| q14 | paraphrase | n/a | 0.385 | 1.000 | incident-runbook.md / Database failover |
| q15 | paraphrase | 0.000 | 0.000 | 1.000 | none |
| q16 | keyword | 1.000 | 0.946 | 1.000 | incident-runbook.md / Database failover |
| q17 | keyword | 1.000 | 0.967 | 1.000 | incident-runbook.md / Communication |
| q18 | paraphrase | 1.000 | 0.717 | 0.000 | incident-runbook.md / Severity levels |
| q19 | keyword | 1.000 | 0.963 | 1.000 | onboarding.md / Day one |
| q20 | paraphrase | n/a | 0.395 | 1.000 | onboarding.md / Day one |
| q21 | paraphrase | 1.000 | 0.671 | 1.000 | onboarding.md / Day one |
| q22 | keyword | n/a | 0.433 | 1.000 | onboarding.md / First week |
| q23 | paraphrase | 0.000 | 0.947 | 0.200 | onboarding.md / Day one |
| q24 | paraphrase | 0.667 | 0.639 | 1.000 | onboarding.md / Tooling |
| q25 | keyword | 1.000 | 0.629 | 1.000 | onboarding.md / Tooling |
| q26 | keyword | 1.000 | 0.886 | 1.000 | release-process.md / Before the release |
| q27 | paraphrase | 0.667 | 0.682 | 0.333 | release-process.md / Before the release |
| q28 | keyword | 1.000 | 0.851 | 1.000 | release-process.md / Deploying |
| q29 | paraphrase | 1.000 | 0.000 | 0.000 | none |
| q30 | keyword | 1.000 | 0.806 | 1.000 | release-process.md / Rolling back |
| q31 | paraphrase | 1.000 | 0.774 | 0.500 | release-process.md / Rolling back |
| q32 | paraphrase | 0.600 | 0.000 | 0.500 | release-process.md / Rolling back |
| q33 | keyword | n/a | 0.439 | 1.000 | release-process.md / Rolling back |
| q34 | keyword | 1.000 | 0.866 | 1.000 | search-design-notes.md / Lexical search |
| q35 | paraphrase | 0.667 | 0.902 | 1.000 | search-design-notes.md / Semantic search |
| q36 | paraphrase | 1.000 | 0.000 | 0.250 | none |
| q37 | keyword | 1.000 | 0.625 | 1.000 | search-design-notes.md / Reciprocal rank fusion |
| q38 | paraphrase | 0.750 | 0.647 | 1.000 | search-design-notes.md / Reciprocal rank fusion |
| q39 | keyword | 0.667 | 0.889 | 1.000 | data-retention.md / Deletion requests; data-retention.md / Exceptions |
| q40 | paraphrase | 0.833 | 0.960 | 0.000 | none |
