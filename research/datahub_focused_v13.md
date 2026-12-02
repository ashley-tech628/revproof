# Focused Qwen14 V13 pilot

The editor sees one proposed span and its predicted evidence at inference. During training, cited evidence supplies positive edits; matching out-of-fold V4 selector evidence supplies distractors and conservative abstention examples. V10 adds distinct article edits. The 100-step stop is a pilot inside a 300-step learning-rate schedule, so the checkpoint can resume without restarting.

Run on DataHub from `~/revproof` after uploading `revproof_focused_v13.zip` to `~`:

```bash
cd ~/revproof
unzip -o ~/revproof_focused_v13.zip -d ~/revproof
.venv_blackwell/bin/python -m unittest tests.test_focused_v13 tests.test_qwen14_span tests.test_qwen14_oracle -q
test -s runs/sentence_selector_v4/oof_predictions.jsonl
test -s runs/sentence_selector_v4/protocol.json
test -s runs/span_v2_next100/predictions.jsonl
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
set -o pipefail

.venv_blackwell/bin/python -u -m span_editor.evaluate_focused_v13 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --v2-predictions runs/span_v2_next100/predictions.jsonl \
  --max-rows 20 --max-candidates 2 \
  --output runs/qwen14_focused_v13_base_seen20 \
  2>&1 | tee runs/qwen14_focused_v13_base_seen20.log

.venv_blackwell/bin/python -u -m span_editor.train_focused_v13 \
  --v2-train data/fruit/span_v2/span_train_v2.jsonl \
  --v2-dev data/fruit/span_v2/span_dev_v2.jsonl \
  --v10-train data/fruit/sentence_v10/train.jsonl \
  --v10-dev data/fruit/sentence_v10/dev.jsonl \
  --v4-train data/fruit/sentence_v4/train.jsonl \
  --oof runs/sentence_selector_v4/oof_predictions.jsonl \
  --max-steps 300 --stop-after-steps 100 \
  --output runs/qwen14_focused_v13 \
  2>&1 | tee runs/qwen14_focused_v13_100.log
```

The output protocol should show at least 100 `rows_with_matching_oof` and both positive and negative encoded cases. If these checks fail, stop and inspect the protocol and log. The 100-step adapter is exploratory; do not interpret it as a converged model.

```bash
.venv_blackwell/bin/python -u -m span_editor.evaluate_focused_v13 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --v2-predictions runs/span_v2_next100/predictions.jsonl \
  --adapter runs/qwen14_focused_v13/adapter \
  --max-rows 20 --max-candidates 2 \
  --output runs/qwen14_focused_v13_100_seen20 \
  2>&1 | tee runs/qwen14_focused_v13_100_seen20.log

cat runs/qwen14_focused_v13_100_seen20/summary.json
```

If the pilot yields valid edits and training behaves normally, continue the same 300-step schedule:

```bash
ck=/tmp/revproof_v13/qwen14_focused_v13/trainer_state/checkpoint-100
test -s "$ck/trainer_state.json" && test -s "$ck/optimizer.pt"

.venv_blackwell/bin/python -u -m span_editor.train_focused_v13 \
  --v2-train data/fruit/span_v2/span_train_v2.jsonl \
  --v2-dev data/fruit/span_v2/span_dev_v2.jsonl \
  --v10-train data/fruit/sentence_v10/train.jsonl \
  --v10-dev data/fruit/sentence_v10/dev.jsonl \
  --v4-train data/fruit/sentence_v4/train.jsonl \
  --oof runs/sentence_selector_v4/oof_predictions.jsonl \
  --max-steps 300 --stop-after-steps 300 --resume "$ck" \
  --output runs/qwen14_focused_v13 \
  2>&1 | tee runs/qwen14_focused_v13_100_to300.log

.venv_blackwell/bin/python -u -m span_editor.evaluate_focused_v13 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --v2-predictions runs/span_v2_next100/predictions.jsonl \
  --adapter runs/qwen14_focused_v13/adapter \
  --max-rows 20 --max-candidates 2 \
  --output runs/qwen14_focused_v13_300_seen20 \
  2>&1 | tee runs/qwen14_focused_v13_300_seen20.log

cat runs/qwen14_focused_v13_300_seen20/summary.json
```

Keep this inspected 20-row result as a development diagnostic. If it improves over the paired V2 condition, expand to inspected 100 and conduct blinded semantic/evidence review on a held-out set. Exact match alone is not a factual-support measure.
