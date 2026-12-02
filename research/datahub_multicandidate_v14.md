# V14 paired candidate-selection pilot

V13 accepted the first valid generated edit, so it never selected candidate 1 in the inspected 20-row sample. V14 reuses the existing first-candidate generation, generates the missing second candidate, and asks the same Qwen14 model to choose between the two complete proposed sentences using the displayed evidence. The judge sees neither the gold article nor gold edit location. No additional training is required for this pilot.

Upload `revproof_multicandidate_v14.zip` to `~`, then run:

```bash
cd ~/revproof
unzip -o ~/revproof_multicandidate_v14.zip -d ~/revproof
.venv_blackwell/bin/python -m unittest tests.test_multicandidate_v14 tests.test_focused_v13 -q
test -s runs/qwen14_focused_v13_base_seen20/predictions.jsonl
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
set -o pipefail

.venv_blackwell/bin/python -u -m span_editor.evaluate_multicandidate_v14 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --v2-predictions runs/span_v2_next100/predictions.jsonl \
  --reuse-v13 runs/qwen14_focused_v13_base_seen20/predictions.jsonl \
  --max-rows 20 --max-candidates 2 \
  --output runs/qwen14_multicandidate_v14_base_seen20 \
  2>&1 | tee runs/qwen14_multicandidate_v14_base_seen20.log

cat runs/qwen14_multicandidate_v14_base_seen20/summary.json
```

`gold_splice_reachable` is computed only after prediction, for diagnosis. The important comparisons are `first_valid` versus `reranked_or_v2`, plus `selected_second` and the manual review of any changed choice. The 20 rows were inspected before; a favorable result is a reason to run a prespecified 100-row paired evaluation, not a new test score.

For a review archive containing no weights:

```bash
tar -czf ~/revproof_v14_base_seen20_review.tgz \
  runs/qwen14_multicandidate_v14_base_seen20/summary.json \
  runs/qwen14_multicandidate_v14_base_seen20/predictions.jsonl \
  runs/qwen14_multicandidate_v14_base_seen20/manual_review.csv
```
