# RAGAS report

Generated 2026-12-04T10:32:27Z by `scripts/eval_ragas.py`. RAGAS 0.4.4; judge `qwen3-16k:14b` (reasoning_effort=none), embeddings `nomic-embed-text`; answers from `llama3.2:3b` via `/answer`, hybrid retrieval, 5 passages each.

Indicative only: 116 labelled questions over a 5-document demo corpus, scored by one small local judge. Not a benchmark, and not gated in CI.

| metric | all | keyword | paraphrase |
|---|---|---|---|
| faithfulness | 0.847 (n=116) | 0.950 (n=57) | 0.747 (n=59) |
| answer_relevancy | 0.743 (n=116) | 0.842 (n=57) | 0.646 (n=59) |
| context_precision_with_reference | 0.868 (n=116) | 0.950 (n=57) | 0.789 (n=59) |

Judge calls: 1160 chat, 232 embedding. Prompt tokens: max 1436, mean 978.2, window 16384; possibly truncated: 0. `<think>` in content: 0; calls that reasoned: 0. Contexts matching /answer's citations: 116/116.

Answers that are only a citation marker (no claim, so faithfulness cannot be scored and is left out of its mean): 0 (none).

## Per item

| id | kind | faithfulness | answer_relevancy | context_precision | cited |
|---|---|---|---|---|---|
| q01 | keyword | 1.000 | 1.000 | 1.000 | data-retention.md / Retention periods |
| q02 | paraphrase | 0.333 | 0.667 | 1.000 | data-retention.md / Retention periods |
| q03 | keyword | 1.000 | 0.852 | 1.000 | data-retention.md / Retention periods |
| q04 | paraphrase | 1.000 | 0.696 | 0.500 | data-retention.md / Retention periods |
| q05 | keyword | 1.000 | 0.931 | 1.000 | data-retention.md / Deletion requests |
| q06 | paraphrase | 1.000 | 0.601 | 1.000 | data-retention.md / Deletion requests |
| q07 | paraphrase | 0.500 | 0.000 | 1.000 | none |
| q08 | paraphrase | 1.000 | 0.656 | 0.500 | data-retention.md / Exceptions |
| q09 | keyword | 1.000 | 1.000 | 1.000 | data-retention.md / Exceptions |
| q10 | keyword | 1.000 | 0.848 | 1.000 | incident-runbook.md / Severity levels |
| q11 | paraphrase | 1.000 | 0.388 | 0.500 | incident-runbook.md / Severity levels |
| q12 | paraphrase | 0.571 | 0.583 | 0.333 | incident-runbook.md / Severity levels |
| q13 | keyword | 1.000 | 0.789 | 1.000 | incident-runbook.md / Database failover |
| q14 | paraphrase | 1.000 | 0.629 | 1.000 | incident-runbook.md / Database failover |
| q15 | paraphrase | 0.000 | 0.000 | 1.000 | none |
| q16 | keyword | 1.000 | 0.946 | 1.000 | incident-runbook.md / Database failover |
| q17 | keyword | 1.000 | 0.967 | 1.000 | incident-runbook.md / Communication |
| q18 | paraphrase | 1.000 | 0.756 | 1.000 | incident-runbook.md / Communication |
| q19 | keyword | 1.000 | 0.963 | 1.000 | onboarding.md / Day one |
| q20 | paraphrase | 1.000 | 0.733 | 1.000 | onboarding.md / Day one |
| q21 | paraphrase | 0.000 | 0.000 | 0.500 | none |
| q22 | keyword | 1.000 | 0.913 | 1.000 | onboarding.md / First week |
| q23 | paraphrase | 0.000 | 0.559 | 0.200 | onboarding.md / First week |
| q24 | paraphrase | 0.667 | 0.607 | 1.000 | onboarding.md / Tooling |
| q25 | keyword | 1.000 | 0.629 | 1.000 | onboarding.md / Tooling |
| q26 | keyword | 1.000 | 0.886 | 1.000 | release-process.md / Before the release |
| q27 | paraphrase | 1.000 | 0.901 | 1.000 | release-process.md / Before the release |
| q28 | keyword | 0.500 | 0.850 | 0.333 | release-process.md / Deploying |
| q29 | paraphrase | 1.000 | 0.000 | 0.000 | none |
| q30 | keyword | 1.000 | 0.806 | 1.000 | release-process.md / Rolling back |
| q31 | paraphrase | 1.000 | 0.771 | 0.500 | release-process.md / Rolling back |
| q32 | paraphrase | 0.333 | 0.591 | 0.500 | incident-runbook.md / Database failover |
| q33 | keyword | 1.000 | 1.000 | 1.000 | release-process.md / Rolling back |
| q34 | keyword | 1.000 | 0.866 | 1.000 | search-design-notes.md / Lexical search |
| q35 | paraphrase | 0.667 | 0.902 | 1.000 | search-design-notes.md / Semantic search |
| q36 | paraphrase | 0.000 | 0.000 | 0.333 | none |
| q37 | keyword | 1.000 | 0.625 | 1.000 | search-design-notes.md / Reciprocal rank fusion |
| q38 | paraphrase | 0.750 | 0.647 | 1.000 | search-design-notes.md / Reciprocal rank fusion |
| q39 | keyword | 1.000 | 0.861 | 1.000 | data-retention.md / Deletion requests; data-retention.md / Exceptions |
| q40 | paraphrase | 0.571 | 0.000 | 0.000 | none |
| q41 | paraphrase | 1.000 | 0.685 | 1.000 | data-retention.md / Retention periods |
| q42 | keyword | 1.000 | 0.832 | 1.000 | data-retention.md / Retention periods |
| q43 | keyword | 1.000 | 0.808 | 1.000 | data-retention.md / Retention periods |
| q44 | paraphrase | 1.000 | 0.628 | 1.000 | data-retention.md / Retention periods |
| q45 | keyword | 1.000 | 0.885 | 1.000 | data-retention.md / Retention periods |
| q46 | keyword | 1.000 | 0.852 | 1.000 | data-retention.md / Retention periods |
| q47 | paraphrase | 1.000 | 0.799 | 1.000 | data-retention.md / Deletion requests |
| q48 | paraphrase | 1.000 | 0.940 | 1.000 | data-retention.md / Deletion requests |
| q49 | paraphrase | 0.667 | 0.854 | 0.833 | data-retention.md / Deletion requests |
| q50 | keyword | 1.000 | 0.753 | 1.000 | data-retention.md / Deletion requests |
| q51 | keyword | 1.000 | 0.888 | 1.000 | data-retention.md / Deletion requests |
| q52 | keyword | 1.000 | 0.965 | 1.000 | data-retention.md / Deletion requests |
| q53 | paraphrase | 1.000 | 0.790 | 1.000 | data-retention.md / Exceptions |
| q54 | keyword | 1.000 | 1.000 | 1.000 | data-retention.md / Deletion requests |
| q55 | keyword | 1.000 | 0.445 | 1.000 | incident-runbook.md / Severity levels |
| q56 | paraphrase | 1.000 | 0.602 | 1.000 | incident-runbook.md / Severity levels |
| q57 | paraphrase | 0.000 | 0.760 | 0.500 | onboarding.md / First week |
| q58 | paraphrase | 0.333 | 0.849 | 1.000 | incident-runbook.md / Severity levels |
| q59 | keyword | 1.000 | 0.952 | 1.000 | incident-runbook.md / Severity levels |
| q60 | keyword | 1.000 | 0.939 | 1.000 | incident-runbook.md / Severity levels |
| q61 | keyword | 1.000 | 0.754 | 1.000 | incident-runbook.md / Database failover |
| q62 | paraphrase | 1.000 | 0.891 | 1.000 | incident-runbook.md / Database failover |
| q63 | paraphrase | 1.000 | 0.612 | 1.000 | incident-runbook.md / Database failover |
| q64 | paraphrase | 1.000 | 0.812 | 1.000 | incident-runbook.md / Database failover |
| q65 | keyword | 1.000 | 0.656 | 1.000 | incident-runbook.md / Database failover |
| q66 | keyword | 1.000 | 0.852 | 1.000 | incident-runbook.md / Database failover |
| q67 | paraphrase | 0.000 | 0.707 | 1.000 | none |
| q68 | paraphrase | 1.000 | 0.784 | 1.000 | incident-runbook.md / Communication |
| q69 | keyword | 0.500 | 0.970 | 1.000 | incident-runbook.md / Communication |
| q70 | keyword | 1.000 | 0.834 | 0.500 | incident-runbook.md / Communication |
| q71 | paraphrase | 1.000 | 0.877 | 1.000 | onboarding.md / Day one |
| q72 | paraphrase | 0.250 | 0.852 | 0.500 | onboarding.md / Day one |
| q73 | paraphrase | 1.000 | 0.555 | 1.000 | onboarding.md / Day one |
| q74 | keyword | 1.000 | 0.829 | 1.000 | onboarding.md / Day one |
| q75 | keyword | 1.000 | 0.867 | 1.000 | onboarding.md / Day one |
| q76 | keyword | 1.000 | 0.739 | 1.000 | onboarding.md / First week |
| q77 | keyword | 1.000 | 0.766 | 1.000 | onboarding.md / First week |
| q78 | keyword | 1.000 | 0.464 | 0.500 | onboarding.md / First week |
| q79 | keyword | 1.000 | 0.833 | 1.000 | onboarding.md / First week |
| q80 | paraphrase | 1.000 | 0.754 | 0.500 | onboarding.md / Tooling |
| q81 | keyword | 0.500 | 0.736 | 1.000 | onboarding.md / Tooling |
| q82 | paraphrase | 0.750 | 0.539 | 0.500 | onboarding.md / Tooling |
| q83 | keyword | 1.000 | 0.863 | 1.000 | onboarding.md / Tooling |
| q84 | keyword | 1.000 | 1.000 | 1.000 | onboarding.md / Tooling |
| q85 | keyword | 1.000 | 0.709 | 1.000 | release-process.md / Before the release |
| q86 | keyword | 1.000 | 0.673 | 0.333 | release-process.md / Before the release |
| q87 | paraphrase | 1.000 | 0.918 | 1.000 | release-process.md / Before the release |
| q88 | keyword | 1.000 | 0.726 | 0.500 | release-process.md / Before the release |
| q89 | paraphrase | 1.000 | 0.707 | 1.000 | release-process.md / Deploying |
| q90 | paraphrase | 1.000 | 0.000 | 0.000 | none |
| q91 | paraphrase | 0.000 | 0.508 | 0.250 | release-process.md / Deploying |
| q92 | keyword | 1.000 | 0.789 | 1.000 | release-process.md / Deploying |
| q93 | keyword | 1.000 | 1.000 | 1.000 | release-process.md / Deploying |
| q94 | keyword | 1.000 | 0.968 | 1.000 | release-process.md / Deploying |
| q95 | paraphrase | 1.000 | 0.503 | 0.833 | release-process.md / Rolling back |
| q96 | paraphrase | 1.000 | 0.544 | 0.250 | release-process.md / Rolling back |
| q97 | paraphrase | 1.000 | 0.693 | 1.000 | incident-runbook.md / Database failover |
| q98 | paraphrase | 1.000 | 0.649 | 1.000 | release-process.md / Rolling back |
| q99 | keyword | 1.000 | 0.667 | 1.000 | release-process.md / Rolling back |
| q100 | keyword | 1.000 | 0.781 | 1.000 | release-process.md / Rolling back |
| q101 | paraphrase | 1.000 | 0.808 | 1.000 | search-design-notes.md / Lexical search |
| q102 | paraphrase | 0.500 | 0.952 | 1.000 | search-design-notes.md / Lexical search |
| q103 | paraphrase | 1.000 | 0.815 | 1.000 | search-design-notes.md / Lexical search |
| q104 | keyword | 1.000 | 0.966 | 1.000 | search-design-notes.md / Lexical search |
| q105 | paraphrase | 0.667 | 0.846 | 1.000 | search-design-notes.md / Semantic search |
| q106 | paraphrase | 0.500 | 0.964 | 1.000 | search-design-notes.md / Semantic search |
| q107 | paraphrase | 0.500 | 1.000 | 1.000 | search-design-notes.md / Semantic search |
| q108 | keyword | 1.000 | 0.772 | 1.000 | search-design-notes.md / Semantic search |
| q109 | keyword | 0.000 | 0.819 | 1.000 | search-design-notes.md / Semantic search |
| q110 | paraphrase | 0.500 | 1.000 | 1.000 | search-design-notes.md / Reciprocal rank fusion |
| q111 | paraphrase | 1.000 | 0.808 | 1.000 | search-design-notes.md / Reciprocal rank fusion |
| q112 | paraphrase | 1.000 | 0.650 | 1.000 | search-design-notes.md / Reciprocal rank fusion |
| q113 | keyword | 0.667 | 0.970 | 1.000 | search-design-notes.md / Reciprocal rank fusion |
| q114 | keyword | 1.000 | 0.964 | 1.000 | search-design-notes.md / Reciprocal rank fusion |
| q115 | keyword | 1.000 | 1.000 | 1.000 | search-design-notes.md / Reciprocal rank fusion |
| q116 | paraphrase | 1.000 | 0.767 | 0.500 | onboarding.md / First week |
