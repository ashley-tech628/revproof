# V18 pilot: candidate-aware replacement training

The V17 exhaustive 20-article diagnostic generated valid replacements for
73/80 candidates. First-valid reached 4/20 full exact, model likelihood
ranking 2/20, and retrospective best-of-four 5/20. Selection alone cannot
deliver a large gain from that candidate pool.

V17 used 2,956 positive edits and only 234 wrong-evidence negatives. V18 keeps
the same Qwen3-8B prompt, output schema, selected 5,000 edits, and one-pass
QLoRA schedule, but adds one wrong-location negative per eligible single-edit
article. The negative uses the *same cited evidence* with a different marked
span or sentence and targets `{\"replacement\":null}`. Same-sentence spans must
not overlap the silver edit and cannot render the silver revised sentence by
one splice. Multi-edit articles do not supply wrong-location negatives. The
older-evidence negatives remain. This controlled pilot tests whether the
generator can abstain at irrelevant candidate locations without losing the
correct-location edit.

The new negative label is relative to the annotated silver target. It does
not assert that no other factual update is possible. The output and model
cache use `/tmp` because the DataHub home quota was reached by an accidental
Hugging Face download. Preserve the adapter before the DataHub session ends.

Run `bash tools/run_v18_hardneg_datahub.sh` after unzipping the patch into
`~/revproof`. The script trains only if its adapter is absent, then evaluates
the first 20 previously inspected articles. Compare V18 with V17 5k on the
same V2-first candidate order: V17 oracle 4/20, predicted 4/20. Advance to
100 paired articles only after inspecting both oracle and predicted outcomes,
including abstention and candidate trial statuses. A larger, independent
evaluation and human evidence-support review are still needed for a paper.

## Completed DataHub pilot

The run encoded 2,956 positive, 1,809 same-sentence wrong-span, 904
wrong-sentence, and 234 older-evidence negative examples. It trained 1,476
steps in 52 minutes 21 seconds. On the same inspected first 20 articles,
V18's gold-location oracle was exact on 4, changed 12, and returned KEEP on
eight; V17's oracle was exact on 4 and changed all 20. Oracle edit-content F1
fell from 0.6963 to 0.5019. End-to-end V2-first full exact remained 4/20;
edit-content F1 moved from 0.5311 to 0.5400. This is an abstention increase,
not a demonstrated accuracy gain. Do not spend a 100-article evaluation on
this V18 checkpoint before reviewing the saved predictions. The next training
hypothesis is candidate-boundary augmentation: train valid replacements for
alternative spans that can still reconstruct the silver target, so the model
learns the inference candidate distribution rather than just the one gold
span. Wrong-location negatives must be limited to unreachable candidates.
