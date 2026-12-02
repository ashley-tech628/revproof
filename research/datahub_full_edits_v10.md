# V10: full FRUIT sentence edits with noisy evidence

This experiment uses the nine official FRUIT training shards already on
DataHub. Unlike the 10,109-row V2 short-span subset, the converter visits every
article and extracts separately aligned sentence revisions even when an
article has multiple edits. Each training row carries an old sentence, the new
evidence items, and the silver revised sentence. It requires cited evidence,
checks new numbers against citations, and reports every rejection. References
are training labels only; the evaluation prompt sees V2's predicted evidence.

The editor emits one revised sentence. Other article sentences are copied by
code, so generation has no JSON, span boundary, or slot marker to learn.
Training sometimes places a distracting evidence item before the cited item.
This is a controlled first test of wider supervised coverage; it does not
establish factual support and does not guarantee an improvement over V2.

FRUIT data and split: https://github.com/google-research/language/tree/master/language/fruit

## 1. Install and check files

Upload `revproof_full_edits_v10.zip` to the Jupyter file browser root
(`/home/xil277`), then run:

```bash
cd ~/revproof
unzip -o ~/revproof_full_edits_v10.zip -d ~/revproof
.venv_blackwell/bin/python -m unittest tests.test_span_editor_v10 tests.test_span_editor_v2 -q
for i in 0 1 2 3 4 5 6 7 8; do
  test -s "data/fruit/train_$(printf '%05d' "$i").jsonl" || { echo "missing shard $i"; exit 1; }
done
test -s data/fruit/dev_00009.jsonl
test -s data/fruit/span_v2/span_dev_v2.jsonl
test -s runs/span_v2_next100/predictions.jsonl
```

## 2. Convert the full official training split

```bash
cd ~/revproof
set -o pipefail
.venv_blackwell/bin/python -u -m span_editor.full_edits_v10 \
  --train data/fruit/train_0000[0-8].jsonl \
  --dev data/fruit/dev_00009.jsonl \
  --output data/fruit/sentence_v10 \
  2>&1 | tee data/fruit/sentence_v10_convert.log

.venv_blackwell/bin/python - <<'PY'
import json
m=json.load(open('data/fruit/sentence_v10/manifest.json'))
print('train articles:',m['train']['articles'])
print('usable distinct edits:',m['train']['kept_edits'])
print('numeric edits:',m['train']['kept_numeric_edits'])
print('articles with multiple usable edits:',m['train']['kept_multi_edit_articles'])
print('rejections:',{k:v for k,v in m['train'].items() if k not in
      ('articles','kept_edits','kept_numeric_edits','kept_multi_edit_articles')})
PY
```

Check these numbers before GPU training. As a local smoke test, shard 00000
yielded 3,979 usable edits from 11,342 articles. The exact nine-shard total
must come from your manifest; do not extrapolate it as a measured result.

## 3. Tokenization and protocol preflight (no GPU model)

```bash
cd ~/revproof
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1

.venv_blackwell/bin/python -u -m span_editor.train_v10 \
  --train data/fruit/sentence_v10/train.jsonl \
  --dev data/fruit/sentence_v10/dev.jsonl \
  --max-train-edits 50000 --epochs 1.0 --stop-after-steps 500 \
  --output runs/sentence_v10_full500 \
  --prepare-only \
  2>&1 | tee runs/sentence_v10_full500_prepare.log

cat runs/sentence_v10_full500/protocol.json
```

`encoded`, `numeric`, and `multi_edit_article` are counts of distinct examples
that fit the tokenizer limits. Encoded files and checkpoints live under
`/tmp/revproof_v10`, outside the home quota.

## 4. Train to step 500, save a resumable checkpoint

Run the same command without `--prepare-only`:

```bash
cd ~/revproof
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1

.venv_blackwell/bin/python -u -m span_editor.train_v10 \
  --train data/fruit/sentence_v10/train.jsonl \
  --dev data/fruit/sentence_v10/dev.jsonl \
  --max-train-edits 50000 --epochs 1.0 --stop-after-steps 500 \
  --output runs/sentence_v10_full500 \
  2>&1 | tee runs/sentence_v10_full500.log

test -s runs/sentence_v10_full500/adapter/adapter_config.json
test -s /tmp/revproof_v10/sentence_v10_full500/trainer_state/checkpoint-500/trainer_state.json
```

The learning-rate schedule is set for one pass over the distinct encoded edits,
so the saved step-500 checkpoint can continue without restarting. The exact
planned step count is in `protocol.json`. Step 500 is an engineering and
candidate-generation check; it is too early to judge the full-data idea by
exact match alone. Do not copy the large optimizer
checkpoint into home storage. Keep the same `/tmp` filesystem available for
continuation.

## 5. Paired diagnostic against V2

```bash
cd ~/revproof
set -o pipefail
.venv_blackwell/bin/python -u -m span_editor.evaluate_v10 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --v2-predictions runs/span_v2_next100/predictions.jsonl \
  --adapter runs/sentence_v10_full500/adapter \
  --max-rows 20 --max-pairs 4 \
  --output runs/sentence_v10_full500_seen20 \
  2>&1 | tee runs/sentence_v10_full500_seen20.log

cat runs/sentence_v10_full500_seen20/summary.json
```

`v10_raw` applies the first generated candidate; `v10_verified` applies the
first candidate that passes mechanical checks. `candidate_exact_upper_bound`
is a diagnostic that consults gold after generation. It is never used for
selection. The first 20 development IDs have been inspected in earlier work,
so this is a format and architecture gate, not a blind performance estimate.
Compare `v2_forced` and `v10_raw` on the same rows. Inspect incorrect
predictions before spending time on the remaining 2,500 steps.

To share the pilot, package only small files:

```bash
cd ~/revproof
tar -czf ~/revproof_v10_full500_diagnostic.tgz \
  data/fruit/sentence_v10/manifest.json \
  runs/sentence_v10_full500/protocol.json \
  runs/sentence_v10_full500/train_metrics.json \
  runs/sentence_v10_full500_seen20/summary.json \
  runs/sentence_v10_full500_seen20/predictions.jsonl
ls -lh ~/revproof_v10_full500_diagnostic.tgz
```

If the pilot generates valid, meaningful candidate edits, resume at step 500
with the same training arguments plus
`--resume /tmp/revproof_v10/sentence_v10_full500/trainer_state/checkpoint-500`
and set `--stop-after-steps 1000`. Re-evaluate into a new output directory;
then continue to the one-epoch step count from `protocol.json` if warranted.
Do not claim a 60% target from seen silver rows.

## Step-3000 evidence-input ablation

The first 3,000-step paired-input diagnostic stayed at 4/20 exact versus V2's
5/20. The generated-candidate exact upper bound was also 4/20, and 30
candidate outputs were unchanged or empty. Training encoded 9,566 examples
with an added distractor among 36,422 total; the original evaluator placed a
second predicted evidence item beside most candidates. Before additional
training, compare a one-item prompt using the same saved adapter:

```bash
cd ~/revproof
unzip -o ~/revproof_v10_eval_single_fix.zip -d ~/revproof
.venv_blackwell/bin/python -m unittest tests.test_span_editor_v10 tests.test_span_editor_v2 -q
.venv_blackwell/bin/python -u -m span_editor.evaluate_v10 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --v2-predictions runs/span_v2_next100/predictions.jsonl \
  --adapter runs/sentence_v10_full500/adapter \
  --max-rows 20 --max-pairs 4 --evidence-mode single \
  --output runs/sentence_v10_full3000_single_seen20 \
  2>&1 | tee runs/sentence_v10_full3000_single_seen20.log
cat runs/sentence_v10_full3000_single_seen20/summary.json
```

This uses predicted evidence only and changes no trained weights. Keep paired
and single outputs in different directories. Inspect prediction details before
any more GPU training; 20 previously inspected rows are a diagnostic only.
