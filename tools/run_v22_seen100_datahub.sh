#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py=.venv_blackwell/bin/python
out=/tmp/revproof_v22_ranker5k_seen100
resume=()
test -s "$out/predictions.jsonl" && resume+=(--resume)
"$py" -u -m span_editor.evaluate_ranker_v22 \
    --data data/fruit/span_v2/span_dev_v2.jsonl \
    --v2-predictions runs/span_v2_next100/predictions.jsonl \
    --v16-predictions runs/locator_v16_colab_seen100_strict/predictions.jsonl \
    --baseline research/v21_seen100_baseline.jsonl \
    --adapter /tmp/revproof_v21_candidate5k/adapter \
    --ranker /tmp/revproof_v22_ranker5k/model \
    --max-rows 100 --max-candidates 4 --output "$out" \
    "${resume[@]}" 2>&1 | tee /tmp/revproof_v22_ranker5k_seen100.log
cat "$out/summary.json"
