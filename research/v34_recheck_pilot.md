# V34 low-cost generation recheck pilot

V33 checkpoint 450 changed some outputs without improving full exact or
edit-content F1 on the first 30 frozen articles. Do not continue the 3,000-step
training run for this checkpoint.

The CPU boundary-trimming probe on the saved V31 first 100 generated only 12
valid repair variants. The posthoc candidate union remained 44/100 (zero new
exact hits). This rejects boundary trimming as the next GPU experiment.

V34 uses the unchanged V21 Qwen3-14B adapter. For frozen rows 101-130, it
rechecks each saved first-pass replacement at the **same** saved location using
the same evidence item. This requires at most 30 new generations and no
training. These rows are separate from the repeatedly inspected first 100.

It reports paired baseline and recheck exact accuracy, gains, losses, edit-F1,
and the posthoc two-candidate union. A gain in the union only shows candidate
headroom. A gain in the recheck score with few losses would justify testing
the rest of frozen validation; otherwise stop. Even a positive pilot is
development evidence and must be checked on a reserved cohort before a final
claim. The model sees no gold fields during inference.

Run on DataHub after uploading and extracting `revproof_v34_recheck_datahub.zip`:

```bash
cd ~/revproof
unzip -o ~/revproof_v34_recheck_datahub.zip -d ~/revproof
bash tools/run_v34_recheck_datahub.sh
```

The run saves each completed article under
`runs/v34_recheck_101_130/completed_rows/` and resumes after a restart.
Inspect `runs/v34_recheck_101_130/summary.json` first. No longer training
run is warranted before seeing this pilot.

## Observed pilot result

The DataHub run completed all 30 frozen rows. Baseline and recheck both had
3/30 full exact matches, with zero paired gains and zero losses. Only three
outputs changed. Mean edit-content F1 was 0.3703 for the baseline and 0.3556
for the recheck; one recheck input exceeded the 512-token limit. Stop this
prompt variant rather than expanding it to 100 rows.

The locally saved V26 results for the same rows show 5/30 exact even at the
silver gold location and 14/30 with a reconstructable edit in the top-eight
location pool. For comparison, frozen rows 1-30 had baseline 9/30, oracle
15/30 and joint location reachability 19/30. Rows 101-130 are therefore a
harder slice for both location and generation. These posthoc silver
diagnostics explain why the first 30 rows should not be extrapolated.

The next low-cost step is a row-level semantic and evidence audit of the V34
predictions, especially the three changed outputs. Do not infer semantic
failure solely from full-article string mismatch. The DataHub prediction file
is needed for this audit; the local V31 archive already contains the matching
source articles and V26 baseline.
