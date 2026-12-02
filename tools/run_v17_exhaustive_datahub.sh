#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1

rows="${1:-20}"
case "$rows" in 20|100) ;; *) echo "Use 20 or 100 rows" >&2; exit 2 ;; esac
out="/tmp/focused_v17_datahub_5k_exhaustive_seen${rows}"
test -s runs/focused_v17_datahub_5k/adapter/adapter_config.json
test -s runs/span_v2_next100/predictions.jsonl
test -s runs/locator_v16_colab_seen100_strict/predictions.jsonl
test ! -e "$out/predictions.jsonl" || {
    echo "Output already exists: $out" >&2
    exit 2
}
.venv_blackwell/bin/python -m unittest tests.test_focused_v17 -q
.venv_blackwell/bin/python -u -m span_editor.evaluate_focused_v17 \
    --data data/fruit/span_v2/span_dev_v2.jsonl \
    --v2-predictions runs/span_v2_next100/predictions.jsonl \
    --v16-predictions runs/locator_v16_colab_seen100_strict/predictions.jsonl \
    --adapter runs/focused_v17_datahub_5k/adapter \
    --max-rows "$rows" --max-candidates 4 --candidate-order v2 \
    --evaluate-all --output "$out" \
    2>&1 | tee "${out}.log"
cat "$out/summary.json"
