# V35 decision: evidence-first edit planning

## Evidence from the frozen runs

| Diagnostic | Result | Implication |
| --- | ---: | --- |
| V26 selected Qwen3-14B, frozen development | 71/300 silver full exact | Current achieved baseline. |
| Same generator with silver location and citation | 113/300 | Location repair alone cannot reach 150/300 under this generator and prompt. |
| Top-eight reconstructable location/citation | 200/300 | Candidate availability is necessary but insufficient. |
| V31 selected Qwen, first frozen 100 | 27/100 | Current selected score on this inspected cohort. |
| V31 posthoc union across generated edits | 44/100 | A selector alone cannot reach 50/100 on these saved candidates. |
| V30 expanded pool reachability | 88/100 | The pool has location headroom; generation and allocation of trials remain limiting. |
| V27 zero-shot T5Gemma fusion, first 30 | Qwen 9; union 9; selected 4 | Same-location fusion did not add a correct candidate and the synthetic-negative ranker lost hits. |
| V29b trained T5Gemma, first 30 | Qwen union 11; combined union 11 | This branch added no silver-exact complementarity on its pilot. |
| V33 checkpoint 450, first 30 | selected 9 to 9; oracle 15 to 15 | More steps with this training target gave no early signal. |
| V34 recheck, frozen rows 101–130 | 3 to 3 | Same-location reconsideration gave no new exact match. |

The 71-to-150 gap is 79 additional exact articles. Even the current gold-location generator is 37 short of 150. The 44/100 candidate union is a posthoc oracle, so it is not an end-to-end score. Silver exactness is also not factual support; use an independent semantic and evidence-supported review.

## Proposed architecture

1. **Fact and evidence plan.** For each old sentence and candidate evidence item, produce a compact record: subject, relation, new value, time or status, source reference, and old facts that must be removed. Extract table headers and the entire relevant row, not a single unlabelled cell. Train a cross-encoder to rank `(old sentence, evidence fact)` on article-disjoint training examples. Negatives should include same entity with the wrong year, table column, club, team, or relation. No silver target text enters inference.
2. **Edit operation and realization.** Predict `KEEP`, `REPLACE_SENTENCE`, `DELETE_SENTENCE`, or `INSERT_SENTENCE` plus evidence IDs. For replacement, generate a concise revised sentence conditioned on the fact plan and old sentence. A deterministic assembler copies every unaffected sentence byte-for-byte and attaches references. This is inspired by FRUIT's EdiT5 processed output, which marks copied source sentences and cited contexts. It is a distinct supervised target from V10's free-form whole-sentence rewrite: the evidence fact, removed old facts, operation, and copy/reference decisions are explicit.
3. **Parallel candidate mechanisms.** Retain the trained Qwen3-14B span generator. Add the operation-based editor and a literal evidence-value renderer for short names, dates, and table cells. Each branch must add *unique* evidence-supported complete updates; a branch that only paraphrases existing hits has no value for exact recall.
4. **Final selection.** Train a joint scorer on actual generated alternatives from train-only articles. Input: old sentence, normalized evidence record, complete proposed revision, and unchanged context. Labels check whether the new fact is supported, old contradiction removed, and other facts preserved. Include actual wrong outputs from each generator, not only synthetic corruptions. Calibrate on article-disjoint training holdout. A verifier can reject unsupported outputs but cannot recover missing candidates.

## Low-cost sequence and decision gates

1. **CPU feasibility audit, no model training.** On train holdout and the frozen 300, determine whether the proposed fact plan can represent the silver edits, whether a relevant evidence row is actually present, and whether the operation set can reconstruct the article. Report table/text, numeric, and evidence-lexical-gap strata separately. The frozen set is diagnostic only; fit no prompt, threshold, or weights to it.
2. **Independent model ceiling pilot.** On frozen rows 101–130, compare the saved Qwen3-14B outputs with Qwen3-30B-A3B-Instruct-2507 at the *same gold location/evidence* and, separately, at the saved predicted location/evidence. Use one deterministic output per condition. Count paired unique exact gains, losses, edit F1, and evidence-supported complete updates. Run a 4-bit memory preflight on the 24 GB MIG slice; the 30.5B total parameters still need resident quantized weights. Stop this branch if it adds no unique supported completions. This is a capacity/complementarity test, not a trained-system score.
3. **Small supervised operation editor.** First convert 2,000–5,000 article-disjoint training examples to the new plan/operation format, audit 50 records by hand, and train only a short pilot with frequent persistent checkpoints. Compare gold-input generation and predicted-input generation against the paired Qwen baseline on frozen rows 101–130. Proceed to a longer run only if the new branch adds at least several unique complete supported updates without comparable regressions; exact gains are reported separately. No claim of a universal cutoff from 30 examples.
4. **Real-candidate ranker.** Build candidate pools for train articles using held-out generator checkpoints or cross-fitting so the ranker does not see memorized training outputs. Test on a disjoint validation cohort. Promote only if selected accuracy and human-supported completeness both improve over the unchanged Qwen selection. Then run the prespecified frozen 300 and finally the reserved 682 once.

## What to stop

- Do not spend another long run on the V33 continuation or V34 recheck target. Their paired pilots yielded zero exact gains.
- Do not call the 44/100 candidate union an achieved score or try to reach 50 through selection of that saved pool alone.
- Do not spend the next run on a T5Gemma/Qwen vote or synthetic-negative ranker without first showing unique candidates and a ranker that preserves Qwen hits.
- Do not treat a high edit-overlap score, source-token overlap, or the silver answer as proof of factual support.

## Research basis

- Original FRUIT paper: <https://aclanthology.org/2022.naacl-main.269/>. Its EdiT5 format marks copied sentences and evidence references; its metrics are not byte-exact accuracy.
- Official FRUIT data and processed-format documentation: <https://github.com/google-research/language/tree/master/language/fruit>. Use the original article-disjoint training shards when scaling, with provenance checks.
- Recent FRUIT empirical study: <https://aclanthology.org/2026.gem-main.28/>. Evidence structure matters; unsupervised prompt variants are inconsistent and data leakage is a concern.
- Qwen3-30B-A3B-Instruct-2507 model card: <https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507>. 30.5B total, 3.3B activated; hardware feasibility and task gains remain unverified.
