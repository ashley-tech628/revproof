#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_v27_hf_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py=.venv_blackwell/bin/python
train=data/fruit/span_v2/span_train_v2.jsonl
dev=data/fruit/span_v2/span_dev_v2.jsonl
split=research/v25_frozen_development_split.json
seen=runs/span_v2_next100/predictions.jsonl
qwen=runs/qwen14_v21_baseline_validation300/predictions.jsonl
ranker=/tmp/revproof_v27_fusion_ranker
output=${V27_OUT:-runs/v27_fusion_validation100}

for file in "$train" "$dev" "$split" "$seen" "$qwen"; do
  test -s "$file" || { echo "Missing $file" >&2; exit 2; }
done

"$py" -m unittest tests.test_fusion_v27 -q

if ! test -s "$ranker/protocol.json" ||
   ! { test -s "$ranker/model/model.safetensors" ||
        test -s "$ranker/model/pytorch_model.bin"; }; then
  "$py" -u -m span_editor.train_fusion_v27 \
    --train "$train" --output "$ranker" \
    --max-groups 800 --epochs 1 --max-tokens 256 \
    2>&1 | tee /tmp/revproof_v27_fusion_ranker.log
fi

args=(
  --data "$dev" --split "$split" --inspected-predictions "$seen"
  --qwen-predictions "$qwen" --ranker "$ranker"
  --max-rows 100 --stop-after "${1:-30}" --output "$output"
)
if test "${V27_SKIP_T5:-0}" = 1; then args+=(--skip-t5); fi
"$py" -u -m span_editor.evaluate_fusion_v27 "${args[@]}" --prepare-only
"$py" -u -m span_editor.evaluate_fusion_v27 "${args[@]}" \
  2>&1 | tee /tmp/revproof_v27_fusion_validation.log
