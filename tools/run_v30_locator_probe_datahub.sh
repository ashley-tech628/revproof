#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1

py=.venv_blackwell/bin/python
for file in data/fruit/span_v2/span_dev_v2.jsonl \
            research/v25_frozen_development_split.json \
            runs/span_v2_next100/predictions.jsonl \
            runs/qwen14_v21_baseline_validation300/predictions.jsonl \
            runs/qwen14_v21_baseline_validation300/protocol.json \
            runs/v28_multiloc_validation100/predictions.jsonl \
            runs/v28_multiloc_validation100/protocol.json \
            runs/span_locator_v2/model/config.json; do
  test -s "$file" || { echo "Missing $file" >&2; exit 2; }
done

"$py" -m unittest tests.test_probe_locator_v30 -q
"$py" -u -m span_editor.probe_locator_v30 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --split research/v25_frozen_development_split.json \
  --inspected-predictions runs/span_v2_next100/predictions.jsonl \
  --v28-predictions runs/v28_multiloc_validation100/predictions.jsonl \
  --qwen-predictions runs/qwen14_v21_baseline_validation300/predictions.jsonl \
  --v2-locator runs/span_locator_v2/model \
  --new-pairs 6 --max-rows 100 --stop-after "${1:-30}" \
  --output runs/v30_locator_recall100 \
  2>&1 | tee runs/v30_locator_recall100.log
