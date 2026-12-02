#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py=.venv_blackwell/bin/python
base=${V33_BASE_ADAPTER:-runs/qwen14_v21_adapter_backup/adapter}
out=${V33_OUT:-runs/v33_supported14_pilot}
eval_out=${V33_EVAL_OUT:-runs/v33_supported14_validation300}
for file in data/fruit/span_v2/span_train_v2.jsonl \
            data/fruit/span_v2/span_dev_v2.jsonl \
            data/fruit/sentence_v10/train.jsonl \
            data/fruit/sentence_v10/dev.jsonl \
            research/v25_frozen_development_split.json \
            runs/span_v2_next100/predictions.jsonl \
            runs/qwen14_v21_baseline_validation300/predictions.jsonl \
            runs/v31_new_locations100/predictions.jsonl \
            "$base/adapter_config.json"; do
  test -s "$file" || { echo "Missing $file" >&2; exit 2; }
done
"$py" -m unittest tests.test_supported_v33 -q

train_args=(
  --v2-train data/fruit/span_v2/span_train_v2.jsonl
  --v2-dev data/fruit/span_v2/span_dev_v2.jsonl
  --v10-train data/fruit/sentence_v10/train.jsonl
  --v10-dev data/fruit/sentence_v10/dev.jsonl
  --base-adapter "$base" --output "$out"
  --max-v2-rows 4000 --max-v10-edits 12000
  --max-articles 6000 --min-articles 1000
  --max-examples 12000 --max-planned-steps 3000
  --save-steps 50 --resume-auto
)
"$py" -u -m span_editor.train_supported_v33 "${train_args[@]}" --prepare-only
if [[ "${V33_PREPARE_ONLY:-0}" == 1 ]]; then
  exit 0
fi
if ! test -s "$out/adapter/adapter_config.json" || \
   { ! test -s "$out/adapter/adapter_model.safetensors" &&
     ! test -s "$out/adapter/adapter_model.bin"; }; then
  "$py" -u -m span_editor.train_supported_v33 "${train_args[@]}" \
    2>&1 | tee "$out.train.log"
fi

eval_args=(
  --data data/fruit/span_v2/span_dev_v2.jsonl
  --split research/v25_frozen_development_split.json
  --inspected-predictions runs/span_v2_next100/predictions.jsonl
  --baseline-predictions runs/qwen14_v21_baseline_validation300/predictions.jsonl
  --v31-predictions runs/v31_new_locations100/predictions.jsonl
  --adapter "$out/adapter" --output "$eval_out"
  --max-rows "${1:-30}"
)
"$py" -u -m span_editor.evaluate_supported_v33 "${eval_args[@]}" --prepare-only
"$py" -u -m span_editor.evaluate_supported_v33 "${eval_args[@]}" \
  2>&1 | tee "$eval_out.log"
