#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py=.venv_blackwell/bin/python
out=/tmp/revproof_v19_boundary5k
eval_out=/tmp/revproof_v19_boundary5k_seen20

test -s data/fruit/span_v2/span_train_v2.jsonl
test -s data/fruit/span_v2/span_dev_v2.jsonl
test -s data/fruit/sentence_v10/train.jsonl
test -s data/fruit/sentence_v10/dev.jsonl
test -s runs/span_v2_next100/predictions.jsonl
test -s runs/locator_v16_colab_seen100_strict/predictions.jsonl
"$py" -m unittest tests.test_focused_v17 tests.test_focused_v19 -q

if ! test -s "$out/adapter/adapter_config.json"; then
    "$py" -u -m span_editor.train_focused_v19 \
        --v2-train data/fruit/span_v2/span_train_v2.jsonl \
        --v2-dev data/fruit/span_v2/span_dev_v2.jsonl \
        --v10-train data/fruit/sentence_v10/train.jsonl \
        --v10-dev data/fruit/sentence_v10/dev.jsonl \
        --max-v2-rows 2000 --max-v10-edits 3000 \
        --max-variants 2 --max-planned-steps 2000 \
        --logging-steps 50 --output "$out" \
        2>&1 | tee /tmp/revproof_v19_boundary5k_train.log
fi

if test -e "$eval_out/predictions.jsonl"; then
    echo "Evaluation output already exists: $eval_out" >&2
    exit 2
fi
"$py" -u -m span_editor.evaluate_focused_v17 \
    --data data/fruit/span_v2/span_dev_v2.jsonl \
    --v2-predictions runs/span_v2_next100/predictions.jsonl \
    --v16-predictions runs/locator_v16_colab_seen100_strict/predictions.jsonl \
    --adapter "$out/adapter" --candidate-order v2 \
    --max-rows 20 --max-candidates 4 --output "$eval_out" \
    2>&1 | tee /tmp/revproof_v19_boundary5k_seen20.log
cat "$eval_out/summary.json"
