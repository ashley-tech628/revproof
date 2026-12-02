# FRUIT full-article EDIT5 v8

## Hypothesis

The previous v4 editor scored 6/20 exact after rechecking on a previously
inspected development slice. V6 JSON plans scored 0/20 because all candidate
plans were malformed. V7b had only 5/20 exact span masks with the correct
reference in view. Those diagnostics suggest that training a harder locator or
JSON generator first is not a reliable route to more correct article updates.

V8 trains FLAN-T5-XL directly on the official full-article FRUIT input and
EDIT5 target: numbered old sentences, all numbered evidence, copied sentence
markers, and evidence references before new text. This reproduces the *target
structure* of the original EDIT5 paper and uses all nine training shards. It
does not reproduce the paper's 30,000 steps at batch 128 on TPU; no paper
benchmark number should be compared directly with this local pilot.

The strict renderer checks copied sentence order, reference IDs, and whether
numbers newly introduced by an edit occur in its cited evidence. It abstains
when these checks fail. These are mechanical checks, not factual entailment.
Training deliberately filters complete articles containing edits with no
reference marker; the preflight reports those as `edit_without_reference`.
The historical `fruit_data.normalize_fruit` removed every parenthesized number
from a literal edit, including years in prose. V8's renderer preserves those
numbers, and evaluation reports both corrected and legacy exact scores.

## DataHub setup and preflight

The zip is uploaded to the Jupyter home directory. The converted official
FRUIT JSONL shards and `.venv_blackwell` already exist in `~/revproof`.

```bash
cd ~/revproof
unzip -o ~/revproof_edit5_v8_2.zip -d ~/revproof
.venv_blackwell/bin/python -m unittest tests.test_edit5_v8 -q
for i in 0 1 2 3 4 5 6 7 8; do test -s "data/fruit/train_$(printf '%05d' "$i").jsonl" || exit 1; done
test -s data/fruit/dev_00009.jsonl

set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false

.venv_blackwell/bin/python -u -m span_editor.train_edit5_v8 \
  --train data/fruit/train_0000[0-8].jsonl \
  --dev data/fruit/dev_00009.jsonl \
  --max-train-rows 50000 --max-input-length 1024 \
  --max-target-length 384 --max-steps 3000 \
  --scratch-dir /tmp/revproof_edit5_v8 \
  --output runs/fruit_edit5_v8 --prepare-only \
  2>&1 | tee runs/fruit_edit5_v8_preflight.log

cat runs/fruit_edit5_v8/preflight.json
```

Inspect `counts.encoded`, `counts.over_token_limit`, and each rejection reason.
If fewer than 10,000 of the selected 50,000 rows are encoded, pause and send
the JSON report before GPU training. A high over-limit count means the 1024
token input budget is cutting out too much data. `edit_without_reference`
means the silver target contains at least one unreferenced change, so the
whole article is excluded from this evidence-grounded training experiment.
`reconstruction_mismatch` now indicates a true dataset/parser inconsistency.

The tokenizer may warn that a sequence exceeds 512; this script explicitly
filters inputs at 1024 tokens. The warning alone does not imply a crash.

## Train to 1000 of a planned 3000 steps

Run only if preflight coverage is adequate. The 3000-step learning-rate
schedule is retained, but `--stop-after-steps 1000` saves the model and exits
automatically. The optimizer checkpoints go to `/tmp`; the final adapter and
small reports go to `runs/fruit_edit5_v8_pilot1000`.

```bash
cd ~/revproof
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false

.venv_blackwell/bin/python -u -m span_editor.train_edit5_v8 \
  --train data/fruit/train_0000[0-8].jsonl \
  --dev data/fruit/dev_00009.jsonl \
  --max-train-rows 50000 --max-input-length 1024 \
  --max-target-length 384 --max-steps 3000 --stop-after-steps 1000 \
  --save-steps 500 --logging-steps 50 \
  --scratch-dir /tmp/revproof_edit5_v8_pilot1000 \
  --output runs/fruit_edit5_v8_pilot1000 \
  2>&1 | tee runs/fruit_edit5_v8_pilot1000_train.log

test -s runs/fruit_edit5_v8_pilot1000/adapter/adapter_config.json
cat runs/fruit_edit5_v8_pilot1000/train_metrics.json
```

Do not infer accuracy from training loss. The 1000-step pilot presents about
4000 training examples, well below one pass over the eligible examples. The
original EDIT5 study used far more compute. A poor early result might improve
with more training, but it does not justify an automatic continuation.

## Evaluate on the same inspected 20 examples

```bash
cd ~/revproof
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"

.venv_blackwell/bin/python -u -m span_editor.evaluate_edit5_v8 \
  --data data/fruit/dev_00009.jsonl \
  --seen-predictions runs/sentence_v4_edit1000_seen20/predictions.jsonl \
  --adapter runs/fruit_edit5_v8_pilot1000/adapter \
  --output runs/fruit_edit5_v8_pilot1000_seen20 \
  2>&1 | tee runs/fruit_edit5_v8_pilot1000_seen20.log

cat runs/fruit_edit5_v8_pilot1000_seen20/summary.json
tar -czf ~/revproof_edit5_v8_pilot1000_seen20.tgz \
  runs/fruit_edit5_v8_pilot1000/preflight.json \
  runs/fruit_edit5_v8_pilot1000_seen20/summary.json \
  runs/fruit_edit5_v8_pilot1000_seen20/predictions.jsonl
```

Upload the `.tgz` here. Compare corrected and legacy full exact, changed count, format validity,
numeric exact and individual edits with v4 on the *same* IDs. These are seen
silver rows; do not use them as a final generalization claim. Human audit
whether the cited evidence supports the change, especially dates and table
fields. Only after a promising inspected result should one pre-register a
fresh development slice and evaluate it once.

## Sources

- [Original FRUIT paper](https://aclanthology.org/2022.naacl-main.269.pdf):
  EDIT5 output, dataset size, Appendix B compute, and human factuality audit.
- [Official FRUIT rendering code](https://github.com/google-research/language/blob/master/language/fruit/rendering_utils.py):
  copy and evidence markers.
- [2026 empirical FRUIT re-evaluation](https://aclanthology.org/2026.gem-main.28.pdf):
  table evidence quality and prompt limitations.
