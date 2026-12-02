#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=${HF_HOME:-/tmp/revproof_qwen_cache}
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py=.venv_blackwell/bin/python
stage=${1:-pilot}
limit=${2:-30}
adapter=${V40_ADAPTER:-runs/qwen14_v21_adapter_backup/adapter}
train_data=data/fruit/span_v2/span_train_v2.jsonl
dev_data=data/fruit/span_v2/span_dev_v2.jsonl
selector=${V40_SELECTOR:-runs/span_selector_v2/model}
v2=${V40_V2_LOCATOR:-runs/span_locator_v2/model}
split=research/v25_frozen_development_split.json
seen=runs/span_v2_next100/predictions.jsonl
baseline=runs/qwen14_v21_baseline_validation300/predictions.jsonl
train_out=runs/v40_real_train_pool
frozen_out=runs/v40_frozen30
ranker=runs/v40_real_ranker

"$py" -m unittest tests.test_fusion_v40 -q
case "$stage" in
  pilot|collect)
    test "$limit" -ge 1 && test "$limit" -le 500
    "$py" -u -m span_editor.collect_fusion_v40 \
      --mode train --train-data "$train_data" --dev-data "$dev_data" \
      --selector "$selector" --v2-locator "$v2" --adapter "$adapter" \
      --max-rows 500 --stop-after "$limit" --output "$train_out" \
      2>&1 | tee "${train_out}.log"
    ;;
  rank)
    test -s "$train_out/predictions.jsonl" || { echo 'Collect 200 first' >&2; exit 2; }
    "$py" -u -m span_editor.rank_fusion_v40 train \
      --candidates "$train_out/predictions.jsonl" --train-data "$train_data" \
      --output "$ranker" 2>&1 | tee "${ranker}.log"
    ;;
  frozen)
    test "$limit" -ge 1 && test "$limit" -le 30
    "$py" -u -m span_editor.collect_fusion_v40 \
      --mode frozen --dev-data "$dev_data" --split "$split" \
      --inspected-predictions "$seen" --baseline-predictions "$baseline" \
      --adapter "$adapter" --max-rows 30 --stop-after "$limit" \
      --output "$frozen_out" 2>&1 | tee "${frozen_out}.log"
    ;;
  select)
    test -s "$ranker/protocol.json" || { echo 'Train comparator first' >&2; exit 2; }
    test -s "$frozen_out/predictions.jsonl" || { echo 'Collect frozen candidates first' >&2; exit 2; }
    "$py" -u -m span_editor.rank_fusion_v40 apply \
      --mode frozen --candidates "$frozen_out/predictions.jsonl" \
      --comparator "$ranker" --dev-data "$dev_data" --split "$split" \
      --inspected-predictions "$seen" --output runs/v40_frozen30_selected \
      2>&1 | tee runs/v40_frozen30_selected.log
    ;;
  *) echo 'Usage: bash tools/run_v40_fusion_datahub.sh pilot|collect|rank|frozen|select [rows]' >&2; exit 2 ;;
esac
