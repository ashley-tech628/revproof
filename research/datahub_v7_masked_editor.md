# V7: locate multiple spans, then fill them from evidence

## Why this architecture

The V6 pilot generated malformed JSON in all 40 saved candidates and collapsed
source positions to common numbers (often 69). Repairing syntax and anchoring
the literal `old` substrings on the same inspected 20 rows gave only 4/20
silver-exact updates after the mechanical gate, below V4's rechecked 6/20.
Training V6 longer without changing its target would be a poor next experiment.

FRUIT's [EDIT5](https://aclanthology.org/2022.naacl-main.269/) emits a short
edit representation with evidence references instead of rewriting copied
article text. [Seq2Edits](https://aclanthology.org/2020.emnlp-main.418/)
represents changes as source-span operations. [FELIX]
(https://aclanthology.org/2020.findings-emnlp.111/) separates deciding what
to edit from filling missing content. V7 is a new sentence-level pilot inspired
by these ideas, not a reproduction of their architectures or benchmark scores.

V7 has two independently measurable models:

1. A RoBERTa token tagger marks any number of source spans to change, given one
   predicted sentence/evidence pair. It is trained on cross-fitted selector
   pairs, with other-sentence negatives. It never generates character offsets.
2. A FLAN-T5-XL adapter fills those spans using T5's native
   `<extra_id_0> ... <extra_id_1>` sentinel format. All unmasked source
   characters are copied mechanically. The infiller trains on cited
   cross-fitted evidence and conservative predicted distractor examples whose
   target is to copy the old span. The existing V4 surface checks reject
   unsupported names/numbers and some table-column conflicts.

The independent oracle-mask diagnostic identifies whether errors are from
locating spans or filling them. Oracle masks use development labels and are
**never** an end-to-end score. Mechanical support checks do not establish
factual support.

V7 remains limited to one edited sentence per article, because the V4
conversion data has that scope. It does not cover the full FRUIT task.

## 1. Install and run the cheap checks

Upload `revproof_v7_masked_editor.zip` to the Jupyter file browser at `/home/xil277/`.

```bash
cd ~/revproof
unzip -o ~/revproof_v7_masked_editor.zip -d ~/revproof
.venv_blackwell/bin/python -m unittest tests.test_span_editor_v4 tests.test_span_editor_v6 tests.test_span_editor_v7 -q
df -h . /tmp
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
set -o pipefail
.venv_blackwell/bin/python -u -m span_editor.train_tagger_v7 \
  --train data/fruit/sentence_v4/train.jsonl \
  --dev data/fruit/sentence_v4/dev.jsonl \
  --selector-run runs/sentence_selector_v4 \
  --max-train-rows 12000 --max-steps 1000 \
  --output runs/sentence_tagger_v7 --prepare-only \
  2>&1 | tee runs/sentence_tagger_v7_prepare.log
.venv_blackwell/bin/python -u -m span_editor.train_infiller_v7 \
  --train data/fruit/sentence_v4/train.jsonl \
  --dev data/fruit/sentence_v4/dev.jsonl \
  --selector-run runs/sentence_selector_v4 \
  --max-train-rows 12000 --max-steps 750 \
  --output runs/sentence_infiller_v7 --prepare-only \
  2>&1 | tee runs/sentence_infiller_v7_prepare.log
```

Read the short count sections at the bottom of both logs. The reference
preflight on V6 found 9,896 eligible rows and 1,037 numeric rows among 12,000.
The V7 tagger/infiller counts will differ due to token anchoring and length
limits. **Stop before GPU training** if V7 has fewer than about 8,000 positive
pairs or infiller records, or fewer than about 800 numeric positive records;
send the logs for diagnosis. These are pilot decision thresholds, not claims
about achievable accuracy. Source-token alignment must also pass the tests.

## 2. Train the span tagger

```bash
cd ~/revproof
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
.venv_blackwell/bin/python -u -m span_editor.train_tagger_v7 \
  --train data/fruit/sentence_v4/train.jsonl \
  --dev data/fruit/sentence_v4/dev.jsonl \
  --selector-run runs/sentence_selector_v4 \
  --max-train-rows 12000 --max-steps 1000 \
  --output runs/sentence_tagger_v7 \
  2>&1 | tee runs/sentence_tagger_v7.log
test -s runs/sentence_tagger_v7/model/config.json
.venv_blackwell/bin/python -u -m span_editor.probe_tagger_v7 \
  --data data/fruit/sentence_v4/dev.jsonl \
  --candidate-predictions runs/sentence_v4_edit1000_seen20/predictions.jsonl \
  --tagger runs/sentence_tagger_v7/model \
  --output runs/sentence_tagger_v7_seen20.json \
  2>&1 | tee runs/sentence_tagger_v7_seen20.log
```

This model is much smaller than FLAN-T5-XL. It saves its final model under
`runs/sentence_tagger_v7/model`, without optimizer checkpoints in the quota
limited workspace. Read `gold_covered_with_reference`: for a pilot seeking a
substantial gain, require at least 12/20 before spending time on the large
infiller. Otherwise stop and send the tagger probe JSON. Coverage is an upper
bound, not a final score; the V4 baseline is 6/20 exact on these seen rows.

## 3. Train the infiller

```bash
cd ~/revproof
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
.venv_blackwell/bin/python -u -m span_editor.train_infiller_v7 \
  --train data/fruit/sentence_v4/train.jsonl \
  --dev data/fruit/sentence_v4/dev.jsonl \
  --selector-run runs/sentence_selector_v4 \
  --max-train-rows 12000 --max-steps 750 \
  --save-steps 250 --logging-steps 50 \
  --output runs/sentence_infiller_v7 \
  2>&1 | tee runs/sentence_infiller_v7.log
test -s runs/sentence_infiller_v7/adapter/adapter_config.json
```

The encoded examples and restart checkpoints live in `/tmp/revproof_v7_infiller`
to avoid the DataHub home quota. If the same pod survives an interruption,
use `--resume /tmp/revproof_v7_infiller/checkpoints/checkpoint-N` with an
intact checkpoint and the identical training arguments. Do not resume from a
partially written checkpoint.

## 4. Compare on exactly the same inspected 20 rows

```bash
cd ~/revproof
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
.venv_blackwell/bin/python -u -m span_editor.evaluate_v7 \
  --data data/fruit/sentence_v4/dev.jsonl \
  --candidate-predictions runs/sentence_v4_edit1000_seen20/predictions.jsonl \
  --tagger runs/sentence_tagger_v7/model \
  --adapter runs/sentence_infiller_v7/adapter \
  --oracle-diagnostic \
  --output runs/sentence_v7_seen20 \
  2>&1 | tee runs/sentence_v7_seen20.log
cat runs/sentence_v7_seen20/summary.json
```

Read `v7_verified` against `v4_rechecked`, currently 6/20. Also read
`candidate_exact_upper_bound`, `oracle_reachable`, `oracle_full_exact`,
`numeric_verified_exact`, `changed`, and `rejections`. If the oracle infiller
is poor, fix infilling before tuning the tagger. If oracle is good but
end-to-end is poor, inspect tagger masks. Do not run the frozen 100 before
the seen diagnostic and manual audit. This keeps the unseen set useful.

To send back the small outputs, upload this archive:

```bash
cd ~/revproof
tar -czf ~/revproof_v7_seen20_results.tgz \
  runs/sentence_tagger_v7/preflight.json \
  runs/sentence_tagger_v7_seen20.json \
  runs/sentence_infiller_v7/preflight.json \
  runs/sentence_v7_seen20/summary.json \
  runs/sentence_v7_seen20/predictions.jsonl
```
