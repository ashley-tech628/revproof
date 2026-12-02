# V31 frozen-100 failure audit

Input archive SHA-256: `a604a140bb66af03b62a9faf5b4612b51346cc023d4a8d7071598b5cce7dd5aa`.
The audit pairs the first 100 frozen IDs across the V26 Qwen baseline, V28,
V30, V31, and the FRUIT development records. The script is
`research/analyze_v31_failure_bundle.py`; its 31 reachable misses are in
`research/v31_reachable_failures.csv`. The exploratory maximum-log-probability
selection for all 100 rows is in `research/v31_maxlogprob_selected.jsonl`.

## Results

| Condition | Full-article silver exact / 100 |
| --- | ---: |
| Qwen single selected edit | 27 |
| Any V28 Qwen candidate | 36 |
| Any V31 Qwen candidate | 44 |
| Highest mean token log probability from saved candidates | 31 |

The last row is an exploratory, label-free selection rule applied after these
experiments were inspected. It gains 7 and loses 3 articles relative to the
single-edit Qwen baseline. It is neither a prespecified result nor an
independent validation score. Candidate-union exact match uses the silver
answer after generation and is not an achievable selector result.

Of the 56 articles without an exact V31 candidate, 25 have no tested candidate
whose sentence, cited reference, and bounded span can reconstruct the silver
edit. The other 31 have such a tested location and at least one generated
output, but no exact full article. The entire V30 location pool reaches 88/100;
the locations actually generated through V31 reach 75/100. V32's proposed
775 further locations increase tested reachability only to 79/100, making it
an inefficient next generation run.

For the 31 reachable misses, 15 have a generated phrase with normalized string
similarity at least 0.8 to the phrase required at the same window; 7 reach 0.9.
Only 1 has normalized full-article equality. Similarity alone does not establish
that the new fact is correct.

## Evidence and error types

For each article, the audit removes old-span tokens from the silver new span,
then checks whether the remaining content tokens occur anywhere in its cited
evidence. This intentionally simple lexical test finds a gap in 32/100
articles. The V31 union is exact in 41/68 articles without a gap and 3/32
with a gap. In the 31 reachable misses, 17 have a gap. Token absence is a
warning, not proof of unsupported content: dates can be spelled differently,
names can be abbreviated, and paraphrases can change wording.

Examples from the 31 reachable misses:

| ID | Observed problem |
| --- | --- |
| 60819578 | The model changes the club to Beitar Jerusalem but leaves the role as “forward”; the silver role “attacking midfielder” is absent from cited evidence by the lexical check. |
| 34509860 | `ViacomCBS's` versus silver `ViacomCBS'`: close surface form, still not exact. |
| 14330683 | The model names Tina Bru but gives “Labour Party” instead of the silver “Conservative”; the party token is absent from cited evidence. |
| 20916497 | The name Hamzah Zainudin is updated, while the term date remains from the old article. |
| 57599789 | `Rhein-Neckar Löwen` versus silver `Rhein Neckar Löwen`: likely a surface variant that needs human semantic review. |

## Next experiment

The current candidate set cannot yield 50 exact selected articles because its
posthoc union contains only 44. Increasing location coverage alone is
inefficient. The next generator experiment should keep the same frozen inputs
and candidate locations, then test a different training regime on additional
train-only, evidence-backed edits. It should first compare gold-location
generation on a small frozen pilot, followed by the complete predicted
pipeline only if gold-location generation improves. This isolates generation
quality from selection and avoids another expensive 100-article run without
a measurable mechanism.

Separately, selection needs real generated alternatives as training negatives.
The prior synthetic-negative fusion ranker lost five of nine Qwen hits on its
30-article pilot. A new ranker should be trained on actual model outputs from
training articles, then tested on a separate frozen cohort. Until a selector
is validated, 44/100 is candidate headroom, not system accuracy.
