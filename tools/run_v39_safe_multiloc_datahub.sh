#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py=.venv_blackwell/bin/python
adapter=${V39_ADAPTER:-runs/qwen14_v21_adapter_backup/adapter}
selector=${V39_SELECTOR:-runs/span_selector_v2/model}
v2=${V39_V2_LOCATOR:-runs/span_locator_v2/model}
data=data/fruit/span_v2/span_dev_v2.jsonl
split=research/v25_frozen_development_split.json
seen=runs/span_v2_next100/predictions.jsonl
qwen=runs/qwen14_v21_baseline_validation300/predictions.jsonl
out=runs/v39_safe_multiloc_261_300

for file in "$py" "$data" "$split" "$seen" "$qwen" \
  "$(dirname "$qwen")/protocol.json" \
  "$adapter/adapter_config.json" "$(dirname "$adapter")/protocol.json" \
  "$selector/config.json" "$v2/config.json"; do
    test -s "$file" || { echo "Missing required file: $file" >&2; exit 2; }
done
"$py" -m unittest tests.test_safe_multiloc_v39 tests.test_multiloc_v38 -q

args=(
  --data "$data" --split "$split" --inspected-predictions "$seen"
  --qwen-predictions "$qwen" --selector "$selector" --v2-locator "$v2"
  --adapter "$adapter" --output "$out"
)
"$py" -u -m span_editor.evaluate_safe_multiloc_v39 "${args[@]}" --prepare-only
"$py" -u -m span_editor.evaluate_safe_multiloc_v39 "${args[@]}" \
  2>&1 | tee "${out}.log"

tar -czf "$HOME/v39_safe_multiloc_261_300_review.tgz" -C "$out" \
  summary.json predictions.jsonl manual_review.csv protocol.json
echo "Review archive: $HOME/v39_safe_multiloc_261_300_review.tgz"
