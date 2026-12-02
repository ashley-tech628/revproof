# V36c fresh transfer audit and trial decision

The CPU preparation selected 157 distinct training articles for a 50-step,
effective-batch-four continuation of the Qwen3-14B adapter. All 50 audited
examples are aligned transfer tables. The fresh 50-row audit found 42 suitable
targets for transfer supervision, six to reject, and two uncertain. This is
not a random accuracy estimate or a certificate of whole-sentence factual
support. Per-row judgments are in `v36c_train_audit50_review.csv`.

The six rejected rows are 7, 12, 18, 34, 36, and 45. Four contain the awkward
phrase `for club X`, one duplicates a semicolon, and one retains `on loan from
Plymouth` despite the table marking the player `Released`. Rows 25 and 29
remain uncertain: the first has a first-name spelling mismatch; the second
retains a loan relationship absent from the transfer row. Seven rows retain
league qualifiers that the single transfer row does not directly establish.

The transfer signal is substantially cleaner than the V36b mixed pool, but
the known target flaws mean a negative 50-step result will not falsify the
sentence-replacement architecture. The pilot is still a useful low-cost test
of whether this explicit table relation changes a pretrained 14B generator
at all. Train only 50 steps, inspect paired gains and losses on frozen
development rows 101–130, and review output fluency. The hard-30 set contains
eight player/team updates, so report that subgroup in addition to overall
metrics; it is too small for a strong conclusion. Do not extend to 150 steps
without a positive paired signal and a cleaner training pool.

DataHub commands:

```bash
cd ~/revproof
V36_STAGE=train bash tools/run_v36_sentence_datahub.sh
V36_STAGE=eval bash tools/run_v36_sentence_datahub.sh
cat runs/v36c_transfer14_hard30/summary.json
```

The runner recomputes and verifies the prepared 157 examples and adapter
lineage before training. It saves checkpoints at steps 25 and 50. Evaluation
uses the unchanged hard-30 rows and the frozen 14B baseline; no gold answers
are used to select outputs.
