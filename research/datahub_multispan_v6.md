# V6 multi-span edit plan pilot

The single-value oracle probe on 12,000 train rows reconstructed only 2,022
edits (16.9%), including 58 of 1,319 numeric edits (4.4%). Its narrow output
space is unsuitable as the main editor. The V5 verifier also did not improve
the revised V4 gate on the 20 inspected development rows. The candidate
generator is the current bottleneck: a silver-exact answer appears anywhere
in only 7/20 saved candidate lists, and in neither numeric row.

This pilot changes the generator's output from a whole sentence to a list of
source-offset edits. Unchanged characters are copied by the application
code. One plan can replace several spans, insert text, or delete text. The
plan names the evidence item used in the prompt and includes the exact old
substring for each operation. Malformed, mismatched, or excessive edits are
rejected. This is inspired by [FRUIT's EDiT5 compressed, cited output]
(https://aclanthology.org/2022.naacl-main.269.pdf) and [Seq2Edits' span-level
operations](https://aclanthology.org/2020.emnlp-main.418/), adapted to the
project's single-sentence data. It is a new experimental architecture, not a
reproduction of either paper.

The trainer uses the official train partition and the existing OOF selector.
Each prompt includes up to three OOF-predicted evidence items for the edited
sentence, including distractors. A training row is used only when that
out-of-fold list contains a silver cited item, so a gold reference is never
injected into a prompt that would not have retrieved it. The target plan
names the cited item. The first run checks encoding coverage. It trains only
on positive silver edits and uses the V4 mechanical gate at inference. The
gate is not a factual entailment test. The 20-row comparison uses the same
saved V4 selector pairs; the frozen next 100 remain untouched.

## 1. Install and check the target representation

```bash
cd ~/revproof
unzip -o ~/revproof_multispan_v6.zip -d ~/revproof
.venv_blackwell/bin/python -m unittest tests.test_span_editor_v4 tests.test_span_editor_v6 -q
df -h . /tmp
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
.venv_blackwell/bin/python -u -m span_editor.train_editor_v6 \
  --train data/fruit/sentence_v4/train.jsonl \
  --dev data/fruit/sentence_v4/dev.jsonl \
  --selector-run runs/sentence_selector_v4 \
  --max-train-rows 12000 --max-steps 1000 \
  --output runs/sentence_editor_v6 --prepare-only \
  2>&1 | tee runs/sentence_editor_v6_prepare.log
cat runs/sentence_editor_v6/encoding_preflight.json
```

Read `encoded_rows / selected_rows` and
`numeric_encoded_rows / numeric_rows`. If either is unexpectedly low, inspect
`skipped_missing_oof_reference`, `skipped_edit_count`, and
`skipped_token_limit` before spending GPU time. The
preflight loads the tokenizer but does not load the model.

## 2. Train only after preflight passes

```bash
cd ~/revproof
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
.venv_blackwell/bin/python -u -m span_editor.train_editor_v6 \
  --train data/fruit/sentence_v4/train.jsonl \
  --dev data/fruit/sentence_v4/dev.jsonl \
  --selector-run runs/sentence_selector_v4 \
  --max-train-rows 12000 --max-steps 1000 \
  --save-steps 500 --logging-steps 50 \
  --output runs/sentence_editor_v6 \
  2>&1 | tee runs/sentence_editor_v6.log
test -s runs/sentence_editor_v6/adapter/adapter_config.json
```

Training token examples and checkpoints live in `/tmp/revproof_v6_editor`
to protect the course workspace quota. If the same pod remains alive after
an interruption, rerun the identical training command with `--resume
/tmp/revproof_v6_editor/checkpoints/checkpoint-N` for the newest complete
checkpoint. Avoid using a partially written checkpoint. The final adapter
is stored under `runs/sentence_editor_v6/adapter`.

## 3. Compare the same seen 20 rows

```bash
cd ~/revproof
set -o pipefail
.venv_blackwell/bin/python -u -m span_editor.evaluate_v6 \
  --data data/fruit/sentence_v4/dev.jsonl \
  --candidate-predictions runs/sentence_v4_edit1000_seen20/predictions.jsonl \
  --adapter runs/sentence_editor_v6/adapter \
  --output runs/sentence_editor_v6_seen20 \
  2>&1 | tee runs/sentence_editor_v6_seen20.log
cat runs/sentence_editor_v6_seen20/summary.json
```

Compare `v6_verified` against `v4_rechecked`, not only the archived V4
verifier. Examine `invalid_edit_plan`, changed fraction, numeric exact, and
individual edits. A positive result on these previously seen silver labels
would justify a fresh held-out evaluation; it would not establish factual
support without an audit.
