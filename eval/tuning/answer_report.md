# /answer generation tuning

Answer model `llama3.2:3b`, temperature 0; retrieval: tuned hybrid, cached per question. Chosen on 60 dev questions, scored once on 56 test questions. Objective: share of `useful` answers (not citation-only, cites a gold passage, covers >= 50% of the reference's content words).

**Chosen: prompt `current`, 5 passages, retry on.**

## Dev

| prompt | passages | retry | useful | citation-only | cites gold | false refusal | ref recall |
|---|---|---|---|---|---|---|---|
| current | 5 | on | 0.800 | 0.000 | 0.917 | 0.000 | 0.747 |
| current | 3 | on | 0.750 | 0.000 | 0.933 | 0.000 | 0.717 |
| sentence | 5 | off | 0.750 | 0.000 | 0.967 | 0.000 | 0.682 |
| sentence | 5 | on | 0.750 | 0.000 | 0.967 | 0.000 | 0.682 |
| sentence_example | 5 | off | 0.683 | 0.000 | 0.967 | 0.000 | 0.662 |
| sentence_example | 5 | on | 0.683 | 0.000 | 0.967 | 0.000 | 0.662 |
| sentence | 3 | off | 0.683 | 0.000 | 0.933 | 0.000 | 0.645 |
| sentence | 3 | on | 0.683 | 0.000 | 0.933 | 0.000 | 0.645 |
| current | 5 | off | 0.650 | 0.200 | 0.917 | 0.000 | 0.618 |
| sentence_example | 3 | off | 0.633 | 0.000 | 0.917 | 0.000 | 0.621 |
| sentence_example | 3 | on | 0.633 | 0.000 | 0.917 | 0.000 | 0.621 |
| current | 3 | off | 0.633 | 0.217 | 0.933 | 0.000 | 0.592 |

## Test split (held out)

| setting | useful | 95% CI | citation-only | cites gold | false refusal | ref recall |
|---|---|---|---|---|---|---|
| current | 0.696 | 0.571-0.821 | 0.143 | 0.857 | 0.036 | 0.652 |
| chosen | 0.821 | 0.714-0.911 | 0.000 | 0.875 | 0.036 | 0.744 |

Paired bootstrap, chosen - current, `useful`: +0.1250, 95% CI [+0.0536, +0.2143], P(not better) = 0.000.
