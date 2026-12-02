# Continue the strongest V2 infiller on new short edits

This is a focused continuation of V2, not a new output format. V2 remains the
best measured editor. Its existing FLAN-T5-XL LoRA adapter is the starting
weight. The exact V2 prompt, short-span target, 80-character span cap, and
mechanical source copy are retained. The official full-corpus V10 conversion
supplies edits from articles absent from the original V2 train set. Original
V2 training rows are replayed alongside them to limit forgetting.

On the locally available first FRUIT train shard, 3,979 V10 edits yielded
1,490 additional short, cited edits from articles absent from V2 training.
The nine-shard DataHub preflight must determine the real total; do not
extrapolate the one-shard count as a measured full-corpus result. V11's broad
windows and whole-sentence V10 targets are excluded because their pilots
generated frequent no-ops and unnecessary rewriting.

The known 100-row V2 development output is 20/100 exact. A retrospective,
one-reviewer assessment gives 38/100 complete semantic updates and 50/100
primary fact hits under the explicit [semantic rubric]
(semantic_success_protocol.md). The primary-fact count includes partial edits
and is not a full-document correctness rate. A second, previously uninspected
100-ID slice has been frozen in
`results/span_v2_frozen_dev/semantic_confirmation_next100.json`. Do not run
any model on it until the continuation checkpoint is selected using the seen
diagnostics.

## 1. Install and run CPU checks

Upload `revproof_refine_v2.zip` to `/home/xil277/` through Jupyter.

```bash
cd ~/revproof
unzip -o ~/revproof_refine_v2.zip -d ~/revproof
.venv_blackwell/bin/python -m unittest \
  test_span_editor_refine_v2 test_span_editor_v11 test_span_editor_v2 -q
test -s data/fruit/span_v2/span_train_v2.jsonl
test -s data/fruit/span_v2/span_dev_v2.jsonl
test -s data/fruit/sentence_v10/train.jsonl
test -s runs/span_infiller_v2/adapter/adapter_config.json
test -s runs/span_v2_next100/predictions.jsonl
```

## 2. Tokenization preflight, without GPU model loading

```bash
cd ~/revproof
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1

.venv_blackwell/bin/python -u -m span_editor.train_refine_v2 \
  --v2-train data/fruit/span_v2/span_train_v2.jsonl \
  --v2-dev data/fruit/span_v2/span_dev_v2.jsonl \
  --full-train data/fruit/sentence_v10/train.jsonl \
  --warm-adapter runs/span_infiller_v2/adapter \
  --max-train-edits 50000 --max-steps 4000 \
  --stop-after-steps 1000 --save-steps 500 \
  --output runs/span_v2_refine --prepare-only \
  2>&1 | tee runs/span_v2_refine_prepare.log

cat runs/span_v2_refine/protocol.json
```

Check `new_encoded`, `replay_encoded`, `new_numeric_encoded`, and
`full_corpus_overlap_v2_articles`. Expect many thousands of new short edits
and about ten thousand replay examples. If `new_encoded` is unexpectedly
small, inspect the rejection counts before training. Encoded examples and
checkpoints are under `/tmp/revproof_v2_refine`, protecting the home quota.

## 3. Train to exactly 1,000 steps

Run the same command without `--prepare-only`. The callback saves an adapter
and stops at global step 1,000. At prior FLAN-T5-XL throughput, allow roughly
40–50 minutes plus data encoding; actual time depends on the GPU pod.

```bash
cd ~/revproof
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1

.venv_blackwell/bin/python -u -m span_editor.train_refine_v2 \
  --v2-train data/fruit/span_v2/span_train_v2.jsonl \
  --v2-dev data/fruit/span_v2/span_dev_v2.jsonl \
  --full-train data/fruit/sentence_v10/train.jsonl \
  --warm-adapter runs/span_infiller_v2/adapter \
  --max-train-edits 50000 --max-steps 4000 \
  --stop-after-steps 1000 --save-steps 500 \
  --output runs/span_v2_refine \
  2>&1 | tee runs/span_v2_refine_train1000.log

test -s runs/span_v2_refine/adapter/adapter_config.json
cat runs/span_v2_refine/train_metrics.json
```

## 4. Paired generator test on the already seen 20

This evaluator reuses the *same saved V2 sentence, evidence and span
candidates*. It changes only the infiller adapter. It also tests the new
adapter at the gold span and cited evidence as a separate oracle-location
diagnostic, never as an end-to-end score.

```bash
cd ~/revproof
set -o pipefail
.venv_blackwell/bin/python -u -m span_editor.evaluate_refine_v2 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --v2-predictions runs/span_v2_next100/predictions.jsonl \
  --adapter runs/span_v2_refine/adapter \
  --max-rows 20 --max-candidates 8 \
  --output runs/span_v2_refine_seen20 \
  2>&1 | tee runs/span_v2_refine_seen20.log

cat runs/span_v2_refine_seen20/summary.json
```

Compare `v2_oracle` with `refined_oracle` to isolate generation quality, then
`v2_forced` with `refined_forced` for the pipeline. The automatic near-match
numbers are review hints. Review `manual_review.csv` using the frozen semantic
rubric, including correct paraphrases and partial primary-fact updates.
Training loss alone is not a reason to continue. If the new adapter does not
improve the generator oracle or semantic review, keep V2 and stop. If it does,
evaluate all 100 seen rows before touching the frozen confirmation slice.

```bash
tar -czf ~/revproof_v2_refine_seen20_review.tgz \
  runs/span_v2_refine/protocol.json \
  runs/span_v2_refine/train_metrics.json \
  runs/span_v2_refine_seen20/summary.json \
  runs/span_v2_refine_seen20/predictions.jsonl \
  runs/span_v2_refine_seen20/manual_review.csv
```
