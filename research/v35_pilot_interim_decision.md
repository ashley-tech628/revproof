# V35 interim decision after DataHub pilot

The user supplied the completed CPU audit and Qwen3-30B-A3B-Instruct-2507 summary for frozen rows 101–130. Row-level predictions and manual review are not yet available, so semantic support cannot be judged.

## Paired model result on 30 hard rows

| Condition | Trained Qwen3-14B | Zero-shot Qwen3-30B | Paired gains | Paired losses |
| --- | ---: | ---: | ---: | ---: |
| Silver location and cited item (diagnostic) | 5/30 | 5/30 | 1 | 1 |
| Saved predicted location and item | 3/30 | 2/30 | 0 | 1 |

Predicted edit F1 declined from 0.3703 to 0.3643. The posthoc predicted union remained 3/30. On this pilot, 30B adds no deployable silver-exact candidate at the saved location. Do not expand it to 300 rows or fine-tune it merely on the basis of model size. The allocator emitted an OOM *warning* while mapping a small segment, but the 4-bit model loaded and all 30 rows completed; this is not the cause of the measured result.

## CPU evidence-plan audit

The audit found 33,960 unique training articles after V2/V10 deduplication, and all retained rows were labelled `REPLACE_SENTENCE`. The existing sources therefore do not supervise KEEP, DELETE, or INSERT operations. On frozen300, 296/300 have a cited reference, 162/300 have a cited table item, 122/300 have all novel content tokens within one cited evidence item, and 121/300 have all novel tokens in one surface text sentence or labelled table cell. On hard rows101–130, the corresponding single-unit surface-record count is 10/30.

The lexical counts are conservative proxies. They are **not** a ceiling on semantic evidence support: names can be abbreviated, dates normalized, and target wording paraphrased; conversely, token presence does not establish the correct entity, time, relation, or table column. A strict one-field extractor used as a mandatory gate would discard many potentially valid updates. Use table fields and normalized fact records as *features/candidates* alongside raw evidence, with abstention and human review, rather than forcing every edit through an exact lexical record.

## Revised next experiment

1. Stop the 30B model-swap branch on this cohort. Review row-level predictions only to assess whether any nonexact 30B output is a complete supported update; this cannot change its zero exact gains at predicted locations.
2. Narrow the first supervised operation editor to `REPLACE_SENTENCE` plus a separate KEEP decision learned from train-only negative pairs. Seek separate supervised examples before adding DELETE/INSERT.
3. Build a train-only diagnostic for **removed old facts** and **new evidence facts**, including multi-item evidence and table header–row pairings. Manually inspect 50 sampled records for relation and time errors. Do not train on silver fields from frozen300.
4. Train an edit-plan/short-sentence realization pilot on 2,000–5,000 article-disjoint training rows, with real wrong-evidence and old-fact-retention negatives. Compare at both silver and predicted locations on rows101–130, preserving existing 14B outputs as the paired baseline. Only proceed to a longer run if the new branch adds unique, complete, evidence-supported updates without comparable losses.

The 682 reserved articles remain untouched. Silver exactness, complete semantic update, and evidence support remain separate outcomes.
