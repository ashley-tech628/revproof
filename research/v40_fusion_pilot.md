# V40: real-candidate semantic fusion pilot

The trained Qwen3-14B V21 adapter remains the baseline span generator. On the
same predicted sentence and evidence, V40 adds (1) a deterministic aligned
table-cell copy when a subject and relation column are unambiguous, and (2) a
Qwen3-14B base-model prose plan containing a literal old relation, literal new
evidence relation, and a complete replacement sentence. The latter is a
candidate generator, not a factual verifier. The rest of the article is copied.

The comparator jointly encodes old sentence, cited evidence, complete proposed
sentence, old fact and whether that fact survives. It is trained only on *real*
outputs generated for FRUIT train articles. Candidate 0 is the actual Qwen
baseline and can always be retained. A separate train-article calibration split
chooses a conservative score margin; another train split is the held test.
Rows with no silver-exact candidate do not train the comparator. Silver exact
is a noisy proxy for factual support, so manually inspect every apparent gain
and loss before using the policy. Frozen development 300 has already been
heavily inspected; it is diagnostic only. The reserved 682 are untouched.
The Qwen adapter and locator were previously trained on subsets of FRUIT train;
these train-article partitions are disjoint for *comparator fitting*, but are
not an independent generator test. Only a future untouched split can estimate
end-to-end generalization.
Train candidates use the available V2 locator's first valid proposal; the
saved frozen V26 baseline used an interleaved V2/V16 pool. This mismatch is
recorded, so the frozen paired check is essential before trusting selection.

## Staged DataHub commands

Upload `revproof_v40_fusion_datahub.zip` to `$HOME`, then run:

```bash
cd ~/revproof
unzip -o ~/revproof_v40_fusion_datahub.zip -d ~/revproof
bash tools/run_v40_fusion_datahub.sh pilot 30
```

Inspect `runs/v40_real_train_pool/summary.json` and representative
`manual_review.jsonl` rows for genuine complementary candidates. The 30-row run
keeps the same 500-row manifest and can resume:

```bash
bash tools/run_v40_fusion_datahub.sh collect 200
bash tools/run_v40_fusion_datahub.sh rank
bash tools/run_v40_fusion_datahub.sh frozen 30
bash tools/run_v40_fusion_datahub.sh select
```

If `rank` reports insufficient complementary real positives, collect up to 500
rows with `bash tools/run_v40_fusion_datahub.sh collect 500` and retry. `rank`
refuses to fit if fewer than five train groups contain a new exact
candidate beyond Qwen; do not spend time fitting a comparator when the branches
have no measured complementarity. All collection rows save atomically under
`completed_rows`, so a DataHub restart resumes with the same command. Never
change inputs or checkpoint weights within an existing output directory.

V40 does not train another large generator. This is the minimum-cost test of
branch complementarity and real-negative comparison. If candidate union is
useful but the comparator fails, train a branch-specific adapter or a stronger
claim-level verifier only after inspecting the errors; do not promote silver
exact improvements alone.
