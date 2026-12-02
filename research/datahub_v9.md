# V9 field-copy span editor: DataHub pilot

V9 reuses V2's predicted sentence/span candidates. It trains on the wider
single-sentence V4 training set and uses the V4 selector's out-of-fold (OOF)
evidence predictions to add distractor/KEEP cases. The generator outputs a
short phrase with an optional `{Vn}` marker; the renderer copies that value
from the displayed evidence field and replaces only the selected old span.
The generator does not see the silver target at inference.

This is a **seen-development diagnostic** on the already inspected V2 100-B
slice. It is not a new blind result or a claim of factual support. Table
provenance is surfaced, but the mechanical field check does not prove that
the chosen field has the correct semantic relation. Human audit remains
necessary.

The first V9 preflight selected 5,098 positives, 1,884 copyable positives,
242 numeric positives and 3,073 negatives from 12,000 rows. This balanced
revision repeats copied examples twice, novel-numeric examples five times,
and includes one eligible OOF distractor for every four positives. The
original `runs/sentence_v9_copy400/` protocol is intentionally incompatible:
use the new `_balanced` output directory below. Repetition changes sampling
frequency, not the number of distinct training edits.

## 1. Upload and unpack

Upload `revproof_v9_field_copy_balanced.zip` to the Jupyter file browser root, which is
`/home/xil277` on this DataHub account. Then:

```bash
cd ~/revproof
unzip -o ~/revproof_v9_field_copy_balanced.zip -d ~/revproof
.venv_blackwell/bin/python -m unittest tests.test_span_editor_v9 tests.test_span_editor_v2 -q
```

## 2. Confirm required existing files

```bash
cd ~/revproof
for p in \
  data/fruit/sentence_v4/train.jsonl \
  data/fruit/sentence_v4/dev.jsonl \
  data/fruit/span_v2/span_dev_v2.jsonl \
  runs/sentence_selector_v4/protocol.json \
  runs/sentence_selector_v4/oof_predictions.jsonl \
  runs/span_v2_next100/predictions.jsonl; do
  test -s "$p" || { echo "MISSING: $p"; exit 1; }
done
```

If `runs/span_v2_next100/predictions.jsonl` was moved, locate the paired V2
100-B predictions and substitute its exact path in step 5. Keep all runs and
their IDs distinct.

## 3. Preflight without loading a GPU model

```bash
cd ~/revproof
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false

.venv_blackwell/bin/python -u -m span_editor.train_v9 \
  --train data/fruit/sentence_v4/train.jsonl \
  --dev data/fruit/sentence_v4/dev.jsonl \
  --selector-run runs/sentence_selector_v4 \
  --max-train-rows 12000 --max-steps 400 \
  --output runs/sentence_v9_copy400_balanced \
  --prepare-only \
  2>&1 | tee runs/sentence_v9_copy400_balanced_prepare.log

.venv_blackwell/bin/python - <<'PY'
import json
p = json.load(open('runs/sentence_v9_copy400_balanced/protocol.json'))
print(p['counts'])
PY
```

Check `copy_positive`, `numeric_positive`, `table_copy_positive`, and
`over_token_limit` before spending GPU time. The preparation selects training
IDs by stable hash and rejects train/dev overlap and OOF protocol mismatch.
It stores tokenized examples under `/tmp/revproof_v9/sentence_v9_copy400_balanced/`,
outside the home quota.

## 4. Train the 400-step pilot

Run the same command without `--prepare-only`:

```bash
cd ~/revproof
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false

.venv_blackwell/bin/python -u -m span_editor.train_v9 \
  --train data/fruit/sentence_v4/train.jsonl \
  --dev data/fruit/sentence_v4/dev.jsonl \
  --selector-run runs/sentence_selector_v4 \
  --max-train-rows 12000 --max-steps 400 \
  --output runs/sentence_v9_copy400_balanced \
  2>&1 | tee runs/sentence_v9_copy400_balanced.log

test -s runs/sentence_v9_copy400_balanced/adapter/adapter_config.json
```

Only the final LoRA adapter is saved. Trainer optimizer checkpoints are not
written to home, avoiding the earlier disk quota failure. The 400-step pilot
may still take tens of minutes on the DataHub GPU; its purpose is to reject a
bad architecture before a longer run.

## 5. Paired 20-row diagnostic

```bash
cd ~/revproof
set -o pipefail
.venv_blackwell/bin/python -u -m span_editor.evaluate_v9 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --v2-predictions runs/span_v2_next100/predictions.jsonl \
  --adapter runs/sentence_v9_copy400_balanced/adapter \
  --max-rows 20 --max-candidates 8 \
  --output runs/sentence_v9_copy400_balanced_seen20 \
  2>&1 | tee runs/sentence_v9_copy400_balanced_seen20.log

cat runs/sentence_v9_copy400_balanced_seen20/summary.json
```

`v9_raw` uses the highest-ranked valid V9 candidate. `v9_gated` also applies
the fixed selector/span thresholds. `v2_forced` and `v2_gated` are read from
the same saved V2 rows. No gold location or reference enters a V9 prompt.
The first 20 rows have been inspected repeatedly, so use this only to debug
format, copy success, numeric behavior and candidate rejection.

If V9 emits mostly `KEEP` or `invalid_format`, inspect predictions before
training longer. If it produces grounded numeric copies and at least matches
V2 on this diagnostic, evaluate the remaining 80 rows with a separate output
directory and `--max-rows 100`. Even that 100 is a seen silver development
slice, not a blind benchmark.

## 6. Send compact artifacts

```bash
cd ~/revproof
tar -czf ~/revproof_v9_copy400_balanced_diagnostic.tgz \
  runs/sentence_v9_copy400_balanced/protocol.json \
  runs/sentence_v9_copy400_balanced/train_metrics.json \
  runs/sentence_v9_copy400_balanced_seen20/evaluation_protocol.json \
  runs/sentence_v9_copy400_balanced_seen20/summary.json \
  runs/sentence_v9_copy400_balanced_seen20/predictions.jsonl
ls -lh ~/revproof_v9_copy400_balanced_diagnostic.tgz
```

Upload the `.tgz` here for analysis. Keep the adapter on DataHub.
