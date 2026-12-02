# V17 one-shard pilot: paired seen-20 audit

The user-supplied `revproof_v17_seen20_review.tgz` contains a complete 225-step,
one-epoch Qwen3-8B QLoRA run. Of 1,500 selected edits, 837 positive and 62
older-evidence negative examples were encoded. Training took 6,466.7 seconds.
The test set is the previously inspected first 20 silver development articles.

| Condition | Full exact / 20 | Changed / 20 | Mean edit content F1 |
| --- | ---: | ---: | ---: |
| V2 forced | 5 | 20 | 0.5601 |
| Qwen3-8B untrained, oracle span and citation | 2 | 19 | 0.5641 |
| V17 trained, oracle span and citation | 5 | 20 | 0.6142 |
| V17 trained, V2-first predicted candidates | 4 | 19 | 0.5023 |

The trained oracle improves by 3 exact articles over the identical untrained
prompt. It still only matches V2 forced exact despite gold location and citation.
End-to-end predicted edits do not exceed V2. These are small, inspected silver
diagnostics, not a blind accuracy result or a factual-support judgment.

The current predicted evaluator stops at its first valid JSON replacement.
Nineteen of 20 articles stop at the first V2 candidate; one exhausts four
candidates without a valid edit. Thus the reported V17 predicted result does
not test the V16 location model's complementary candidates. The evaluation
script now supports `--candidate-order v16` as a separate paired diagnostic.
Run it on the existing adapter; do not retrain to test candidate ordering.

On this slice, V17 predicted is exact for IDs 36222194, 49625783, 3390200,
37994617. V2 forced is exact for 53665488, 36222194, 57877408, 3390200,
37994617. A retrospective union would contain six IDs, but selecting between
systems using the silver reference would leak labels; it is not a result.

Representative failures include omitted qualifiers (e.g. candidate replacements
for IDs 53665488 and 57877408), wrong source location despite a correct oracle
replacement (ID 27276873), and evidence ambiguity (ID 43996224). A subsequent
study should evaluate V16-first candidates on the same 20, then predeclare a
selection rule before moving to a larger held-out set. Another long training
run is not justified by this pilot alone.

The DataHub 5k pilot tests a specific new hypothesis: whether a larger,
article-disjoint training selection improves the same V17 architecture. It uses
up to 2,000 V2 and 3,000 V10 edits, caps the planned one-pass schedule at 1,000
optimizer steps, and evaluates V2-first versus V16-first candidate order on the
same 20 inspected articles. The patch saves the adapter with the review data.
This remains a diagnostic, not a blind final result.
