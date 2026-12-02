#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=${HF_HOME:-/tmp/revproof_qwen_cache}
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py=.venv_blackwell/bin/python
stage=${1:-collect}
amount=${2:-3000}
train=data/fruit/span_v2/span_train_v2.jsonl
v10=data/fruit/sentence_v10/train.jsonl
dev=data/fruit/span_v2/span_dev_v2.jsonl
base=${V41_BASE_ADAPTER:-runs/qwen14_v21_adapter_backup/adapter}
drafts=runs/v41_real_drafts5500
output=runs/v41_local_repair14
split=research/v25_frozen_development_split.json
seen=runs/span_v2_next100/predictions.jsonl
baseline=runs/qwen14_v21_baseline_validation300/predictions.jsonl

"$py" -m unittest tests.test_repair_v41 -q
case "$stage" in
  check|collect)
    test "$amount" -ge 1 && test "$amount" -le 5500
    extra=()
    if test "$stage" = check; then extra+=(--prepare-only); fi
    "$py" -u -m span_editor.collect_repair_v41 \
      --v2-train "$train" --v10-train "$v10" --v2-dev "$dev" \
      --adapter "$base" --cohort-size 5500 --stop-after "$amount" \
      --output "$drafts" "${extra[@]}" 2>&1 | tee "${drafts}_${stage}.log"
    ;;
  prepare|train)
    test -s "$drafts/drafts.jsonl" || { echo 'Collect real drafts first.' >&2; exit 2; }
    extra=()
    if test "$stage" = prepare; then extra+=(--prepare-only); else extra+=(--resume-auto); fi
    "$py" -u -m span_editor.train_repair_v41 \
      --v2-train "$train" --v10-train "$v10" --v2-dev "$dev" \
      --drafts "$drafts/drafts.jsonl" --base-adapter "$base" \
      --output "$output" --steps "${V41_STEPS:-800}" --save-steps 100 \
      "${extra[@]}" 2>&1 | tee "${output}_${stage}.log"
    ;;
  held)
    "$py" -u -m span_editor.evaluate_repair_v41 \
      --mode held --v2-train "$train" --v10-train "$v10" --v2-dev "$dev" \
      --drafts "$drafts/drafts.jsonl" --base-adapter "$base" \
      --repair-adapter "$output/adapter" --output runs/v41_repair_held \
      --limit "$amount" 2>&1 | tee runs/v41_repair_held.log
    ;;
  frozen30)
    "$py" -u -m span_editor.evaluate_repair_v41 \
      --mode frozen --v2-train "$train" --v10-train "$v10" --v2-dev "$dev" \
      --drafts "$drafts/drafts.jsonl" --base-adapter "$base" \
      --repair-adapter "$output/adapter" --split "$split" \
      --inspected-predictions "$seen" --baseline-predictions "$baseline" \
      --start 100 --limit 30 --output runs/v41_repair_frozen101_130 \
      2>&1 | tee runs/v41_repair_frozen101_130.log
    ;;
  frozen300)
    "$py" -u -m span_editor.evaluate_repair_v41 \
      --mode frozen --v2-train "$train" --v10-train "$v10" --v2-dev "$dev" \
      --drafts "$drafts/drafts.jsonl" --base-adapter "$base" \
      --repair-adapter "$output/adapter" --split "$split" \
      --inspected-predictions "$seen" --baseline-predictions "$baseline" \
      --start 0 --limit 300 --output runs/v41_repair_frozen300 \
      2>&1 | tee runs/v41_repair_frozen300.log
    ;;
  *) echo 'Usage: bash tools/run_v41_repair_datahub.sh check|collect|prepare|train|held|frozen30|frozen300 [rows]' >&2; exit 2 ;;
esac
