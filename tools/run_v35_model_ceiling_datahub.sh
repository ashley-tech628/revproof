#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_v35_hf_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py=.venv_blackwell/bin/python
adapter=${V35_BASE_ADAPTER:-runs/qwen14_v21_adapter_backup/adapter}
limit=${V35_LIMIT:-2}
for file in data/fruit/span_v2/span_dev_v2.jsonl \
            research/v25_frozen_development_split.json \
            runs/span_v2_next100/predictions.jsonl \
            runs/qwen14_v21_baseline_validation300/predictions.jsonl \
            runs/qwen14_v21_baseline_validation300/protocol.json \
            "$adapter/adapter_config.json" \
            "$adapter/adapter_model.safetensors"; do
  test -s "$file" || { echo "Missing $file" >&2; exit 2; }
done
"$py" -m unittest tests.test_v35_model_ceiling -q
args=(
  --data data/fruit/span_v2/span_dev_v2.jsonl
  --split research/v25_frozen_development_split.json
  --inspected-predictions runs/span_v2_next100/predictions.jsonl
  --baseline-predictions runs/qwen14_v21_baseline_validation300/predictions.jsonl
  --adapter "$adapter"
  --output runs/v35_qwen30b_hard30
  --limit "$limit"
)
"$py" -u -m span_editor.evaluate_model_ceiling_v35 "${args[@]}" --prepare-only
"$py" -u -m span_editor.evaluate_model_ceiling_v35 "${args[@]}" \
  2>&1 | tee -a runs/v35_qwen30b_hard30.log
