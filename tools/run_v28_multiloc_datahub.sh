#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py=.venv_blackwell/bin/python
qwen=runs/qwen14_v21_baseline_validation300/predictions.jsonl
adapter=${V28_ADAPTER:-runs/qwen14_v21_adapter_backup/adapter}
for file in "$qwen" "$adapter/adapter_config.json" \
            runs/span_selector_v2/model/config.json \
            runs/span_locator_v2/model/config.json; do
  test -s "$file" || { echo "Missing $file" >&2; exit 2; }
done

"$py" -m unittest tests.test_multiloc_v28 -q
args=(
  --data data/fruit/span_v2/span_dev_v2.jsonl
  --split research/v25_frozen_development_split.json
  --inspected-predictions runs/span_v2_next100/predictions.jsonl
  --qwen-predictions "$qwen"
  --selector runs/span_selector_v2/model
  --v2-locator runs/span_locator_v2/model
  --adapter "$adapter"
  --max-rows 100 --stop-after "${1:-30}" --new-candidates 3
  --output runs/v28_multiloc_validation100
)
"$py" -u -m span_editor.evaluate_multiloc_v28 "${args[@]}" --prepare-only
"$py" -u -m span_editor.evaluate_multiloc_v28 "${args[@]}" \
  2>&1 | tee runs/v28_multiloc_validation100.log
