#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1

py=.venv_blackwell/bin/python
adapter=runs/focused_v17_datahub_5k/adapter
test -s "$adapter/adapter_config.json"
"$py" -m unittest tests.test_focused_v17 tests.test_locator_v16 -q

for order in v2 v16; do
  out="runs/focused_v17_datahub_5k_${order}first_seen100"
  test -s "$out/predictions.jsonl"
  "$py" -u -m span_editor.evaluate_focused_v17 \
    --data data/fruit/span_v2/span_dev_v2.jsonl \
    --v2-predictions runs/span_v2_next100/predictions.jsonl \
    --v16-predictions runs/locator_v16_colab_seen100_strict/predictions.jsonl \
    --adapter "$adapter" --candidate-order "$order" \
    --max-rows 100 --max-candidates 4 --output "$out" --resume \
    2>&1 | tee "${out}_resume.log"
done

tar -czf "$HOME/revproof_v17_datahub_5k_seen100_review.tgz" \
  runs/focused_v17_datahub_5k \
  runs/focused_v17_datahub_5k_*first_seen20 \
  runs/focused_v17_datahub_5k_*first_seen100
ls -lh "$HOME/revproof_v17_datahub_5k_seen100_review.tgz"
