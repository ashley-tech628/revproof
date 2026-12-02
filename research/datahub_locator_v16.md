# V16 first-stage experiment: evidence-conditioned edit location

The model in this experiment is **RoBERTa-base QA**, trained on a mix of
reference-aware V2 edits and expanded V10 sentence edits. It predicts the old
text to replace, given one source sentence and one evidence item. A gold
reference is used only to construct training positives and the separate
oracle-evidence diagnostic. The end-to-end diagnostic uses V2's predicted
sentence/evidence pairs. This run does not train a replacement generator or
claim complete article accuracy.

The source conversion and hashes should match the prior V2/V10 experiments.
On the locally available V2 development file, 852/1082 rows pass the
per-reference surface-support audit. The omitted rows are not automatically
false; they need separate handling for paraphrase, grammar-only changes, and
weak citations.

Upload `revproof_locator_v16.zip` to your DataHub home directory, then run:

```bash
cd ~/revproof
unzip -o ~/revproof_locator_v16.zip -d ~/revproof
.venv_blackwell/bin/python -m unittest tests.test_locator_v16 tests.test_span_editor_v2 tests.test_v2_augmentation -q

set -o pipefail
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false

.venv_blackwell/bin/python -u -m span_editor.train_locator_v16 \
  --v2-train data/fruit/span_v2/span_train_v2.jsonl \
  --v2-dev data/fruit/span_v2/span_dev_v2.jsonl \
  --v10-train data/fruit/sentence_v10/train.jsonl \
  --v10-dev data/fruit/sentence_v10/dev.jsonl \
  --max-v2-rows 2000 --max-v10-edits 2000 \
  --output runs/locator_v16_pilot \
  2>&1 | tee runs/locator_v16_pilot.log
```

The protocol printed before training reports how many edits were dropped,
how many positive spans survived tokenization, and the one-pass step count.
Stop if fewer than 100 positives remain; the code also enforces this.

Evaluate the saved locator on the paired V2 development predictions:

```bash
.venv_blackwell/bin/python -u -m span_editor.probe_locator_v16 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --v2-predictions runs/span_v2_next100/predictions.jsonl \
  --model-dir runs/locator_v16_pilot/model \
  --max-rows 100 --max-pairs 6 --max-candidates 8 \
  --output runs/locator_v16_pilot_seen100 \
  2>&1 | tee runs/locator_v16_pilot_seen100.log

cat runs/locator_v16_pilot_seen100/summary.json

tar -czf ~/revproof_locator_v16_review.tgz \
  runs/locator_v16_pilot/protocol.json \
  runs/locator_v16_pilot/train_metrics.json \
  runs/locator_v16_pilot_seen100/summary.json \
  runs/locator_v16_pilot_seen100/predictions.jsonl
```

Upload `~/revproof_locator_v16_review.tgz`. No model weights are needed for
the first analysis.

Interpretation: `predicted_evidence_*` measures an unprivileged location
proposal using V2's evidence pairs. `oracle_evidence_*` uses silver reference
IDs and is a component diagnostic. The paired V2 top-1 and top-8 exact-splice
reachability on these 100 rows are 46 and 73, respectively. If the new model
cannot exceed V2's position coverage even with oracle evidence, the next
experiment should improve span training/architecture. If oracle improves but
predicted evidence does not, the evidence selector is the bottleneck. These
are position upper bounds, not complete revision success rates.
