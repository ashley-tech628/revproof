# Train-only slot-edit feasibility probe

The v5 classifier did not add exact matches to the repaired mechanical gate
on the previously inspected 20-row diagnostic. All 27 mechanically eligible
candidates exceeded its 0.8 threshold. The generator itself produced a
silver-exact candidate for only 7/20 rows and none of the two numeric rows.

Before training another model, this probe checks whether the official
training edit can be reconstructed by copying the old sentence and replacing
one word-aligned span with either a cited table cell or a literal substring
of the cited evidence. It reports oracle coverage for all, numeric, and
nonnumeric rows. These are upper bounds using gold edits and gold references,
not predictive accuracy. It reads **training data only** and uses no GPU.

```bash
cd ~/revproof
unzip -o ~/revproof_slot_v6_probe.zip -d ~/revproof
.venv_blackwell/bin/python -m unittest tests.test_span_editor_v4 -q
.venv_blackwell/bin/python -u -m span_editor.probe_slot_v6 \
  --train data/fruit/sentence_v4/train.jsonl \
  --max-train-rows 12000 \
  --output runs/slot_v6_train_oracle_probe.json
cat runs/slot_v6_train_oracle_probe.json
```

Use `field`, `passage`, and `either` divided by `total` to decide whether a
single-value editor is worth training. Inspect `numeric_either` divided by
`numeric_total` separately. If coverage is low, the next architecture needs
multiple edit spans or a more expressive evidence-to-edit plan. Do not run
the frozen 100 development IDs for this feasibility decision.
