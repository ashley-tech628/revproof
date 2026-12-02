#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py=.venv_blackwell/bin/python
adapter=${V32_ADAPTER:-runs/qwen14_v21_adapter_backup/adapter}
for file in data/fruit/span_v2/span_dev_v2.jsonl \
            research/v25_frozen_development_split.json \
            runs/span_v2_next100/predictions.jsonl \
            runs/qwen14_v21_baseline_validation300/predictions.jsonl \
            runs/v28_multiloc_validation100/predictions.jsonl \
            runs/v30_locator_recall100/predictions.jsonl \
            runs/v31_new_locations100/predictions.jsonl \
            "$adapter/adapter_config.json"; do
  test -s "$file" || { echo "Missing $file" >&2; exit 2; }
done

"$py" -m unittest tests.test_evaluate_v32_remaining -q
args=(
  --data data/fruit/span_v2/span_dev_v2.jsonl
  --split research/v25_frozen_development_split.json
  --inspected-predictions runs/span_v2_next100/predictions.jsonl
  --qwen-predictions runs/qwen14_v21_baseline_validation300/predictions.jsonl
  --v28-predictions runs/v28_multiloc_validation100/predictions.jsonl
  --v30-predictions runs/v30_locator_recall100/predictions.jsonl
  --v31-predictions runs/v31_new_locations100/predictions.jsonl
  --adapter "$adapter" --max-rows 100 --stop-after "${1:-30}"
  --new-candidates 8 --output runs/v32_remaining_locations100
)
"$py" -u -m span_editor.evaluate_v32_remaining "${args[@]}" --prepare-only
if [[ "${V32_PROBE_ONLY:-0}" == 1 ]]; then
  exit 0
fi
"$py" -u -m span_editor.evaluate_v32_remaining "${args[@]}" \
  2>&1 | tee runs/v32_remaining_locations100.log
