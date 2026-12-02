# V11: warm V2 infiller with boundary-robust full-corpus training

The code package is `revproof_window_v11.zip`. Upload it through DataHub's
Jupyter file browser to `/home/xil277/`. The experiment reuses the trained V2
span infiller and its prompt, but creates two training targets per usable V10
edit: the minimal contiguous change and a wider window that includes nearby
unchanged words. At inference it expands **predicted** V2 windows by 40
characters and generates only the replacement phrase. The rest of the old
document is copied mechanically. It does not use the gold edit span or gold
reference to choose an inference candidate.

The full-corpus V10 data has approximately 36,507 distinct aligned edits.
Some rows may be excluded by the single-evidence and token/window checks;
read the exact V11 preflight counts. The V2 adapter is a warm start, so the
500-step pilot is a bounded test, not a full epoch or a promised gain.

## 1. Install and run cheap checks

```bash
cd ~/revproof
unzip -o ~/revproof_window_v11.zip -d ~/revproof
.venv_blackwell/bin/python -m unittest tests.test_span_editor_v11 tests.test_span_editor_v10 tests.test_span_editor_v2 -q
test -s data/fruit/sentence_v10/train.jsonl
test -s data/fruit/sentence_v10/dev.jsonl
test -s data/fruit/span_v2/span_dev_v2.jsonl
test -s runs/span_v2_next100/predictions.jsonl
test -s runs/span_infiller_v2/adapter/adapter_config.json

.venv_blackwell/bin/python -m span_editor.probe_window_v11 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --v2-predictions runs/span_v2_next100/predictions.jsonl
```

For the exact archived 100-row V2 predictions, local verification gave
coverage 61/100 at radius 0, 75/100 at 20, 80/100 at 40, and 81/100 at 80.
These numbers count windows that contain the silver edit **and** have a
silver-cited evidence item. They are only an upper bound on candidate reach.
If DataHub reports different IDs/counts, stop and share the output before
training.

## 2. Tokenization preflight without GPU training

```bash
cd ~/revproof
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1

.venv_blackwell/bin/python -u -m span_editor.train_window_v11 \
  --train data/fruit/sentence_v10/train.jsonl \
  --dev data/fruit/sentence_v10/dev.jsonl \
  --warm-adapter runs/span_infiller_v2/adapter \
  --max-train-edits 50000 --max-steps 2000 \
  --stop-after-steps 500 --save-steps 250 \
  --output runs/span_window_v11 --prepare-only \
  2>&1 | tee runs/span_window_v11_prepare.log

cat runs/span_window_v11/protocol.json
```

Check `usable_distinct_edits`, `minimal_windows`, `expanded_windows`, and
`numeric_windows`. The encoded examples and resumable checkpoints go to
`/tmp/revproof_v11/span_window_v11`; the final adapter and small metadata go
to `runs/span_window_v11`. `/tmp` may be ephemeral between pods.

## 3. Train exactly 500 steps

Run only if the preflight has a substantial number of expanded and numeric
examples and no unexpected errors. This command stops itself at step 500:

```bash
cd ~/revproof
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1

.venv_blackwell/bin/python -u -m span_editor.train_window_v11 \
  --train data/fruit/sentence_v10/train.jsonl \
  --dev data/fruit/sentence_v10/dev.jsonl \
  --warm-adapter runs/span_infiller_v2/adapter \
  --max-train-edits 50000 --max-steps 2000 \
  --stop-after-steps 500 --save-steps 250 \
  --output runs/span_window_v11 \
  2>&1 | tee runs/span_window_v11_train500.log

test -s runs/span_window_v11/adapter/adapter_config.json
cat runs/span_window_v11/train_metrics.json
```

## 4. Paired 20-row generation check

```bash
cd ~/revproof
set -o pipefail
.venv_blackwell/bin/python -u -m span_editor.evaluate_window_v11 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --v2-predictions runs/span_v2_next100/predictions.jsonl \
  --adapter runs/span_window_v11/adapter \
  --max-rows 20 --max-candidates 8 --radius 40 \
  --output runs/span_window_v11_seen20 \
  2>&1 | tee runs/span_window_v11_seen20.log

cat runs/span_window_v11_seen20/summary.json
```

Compare `v11_forced.full_exact` with `v2_forced.full_exact` on the **same**
20 rows. The summary also reports punctuation/case-insensitive word-sequence
matches and high-overlap candidates for review. Inspect
`manual_review.csv`: mark `successful_revision` yes/no/unclear after reading
the old passage, proposed revision, and silver target. Count a semantically
correct requested change even when wording, punctuation, or the silver
citation differs. Record an evidence item separately in
`supporting_evidence_id` when one is available; an empty cell does not force
`successful_revision=no`. Report textual revision success and evidence support
as distinct measures.
The automatic high-overlap count is a review queue, not a success count.
Also inspect `candidate_exact_upper_bound`, the changed count, numeric count,
rejection reasons, and `evidence_flags`. A generated number missing from the
selected evidence item is flagged for review but is not automatically rejected
as a textual revision. Make the continue decision from exact match **and**
the reviewed revision-success count; loss alone cannot decide it. If either
shows a meaningful improvement, run all 100 with a new output directory:

```bash
.venv_blackwell/bin/python -u -m span_editor.evaluate_window_v11 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --v2-predictions runs/span_v2_next100/predictions.jsonl \
  --adapter runs/span_window_v11/adapter \
  --max-rows 100 --max-candidates 8 --radius 40 \
  --output runs/span_window_v11_seen100 \
  2>&1 | tee runs/span_window_v11_seen100.log

cat runs/span_window_v11_seen100/summary.json
```

To send diagnostics back, upload this small archive:

```bash
tar -czf ~/revproof_window_v11_review.tgz \
  runs/span_window_v11/protocol.json \
  runs/span_window_v11/train_metrics.json \
  runs/span_window_v11_seen20/summary.json \
  runs/span_window_v11_seen20/predictions.jsonl \
  runs/span_window_v11_seen20/manual_review.csv
```

This seen development set cannot support a generalization claim. A winning
V11 result needs a newly frozen unseen set and blinded evidence-support audit.
Numeric and table-column errors must be reported separately.

Related work: [FRUIT](https://aclanthology.org/2022.naacl-main.269/),
[EdiT5](https://aclanthology.org/2022.findings-emnlp.156/), and
[FELIX](https://aclanthology.org/2020.findings-emnlp.111/).
