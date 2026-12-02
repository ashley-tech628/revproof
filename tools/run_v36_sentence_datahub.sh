#!/usr/bin/env bash
# Usage: V36_STAGE=prepare|train|eval bash tools/run_v36_sentence_datahub.sh
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=${HF_HOME:-/tmp/revproof_qwen_cache}
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py=.venv_blackwell/bin/python
stage=${V36_STAGE:-prepare}
base=${V36_BASE_ADAPTER:-runs/qwen14_v21_adapter_backup/adapter}
out=${V36_OUT:-runs/v36c_transfer14_pilot50}
eval_out=${V36_EVAL_OUT:-runs/v36c_transfer14_hard30}

for file in data/fruit/span_v2/span_train_v2.jsonl \
            data/fruit/span_v2/span_dev_v2.jsonl \
            data/fruit/sentence_v10/train.jsonl \
            data/fruit/sentence_v10/dev.jsonl \
            research/v25_frozen_development_split.json \
            runs/span_v2_next100/predictions.jsonl \
            runs/qwen14_v21_baseline_validation300/predictions.jsonl \
            runs/qwen14_v21_baseline_validation300/protocol.json \
            "$base/adapter_config.json"; do
  test -s "$file" || { echo "Missing $file" >&2; exit 2; }
done
"$py" -m unittest tests.test_sentence_v36 tests.test_table_alignment_v36 tests.test_relation_gate_v36 -q

train_args=(
  --v2-train data/fruit/span_v2/span_train_v2.jsonl
  --v2-dev data/fruit/span_v2/span_dev_v2.jsonl
  --v10-train data/fruit/sentence_v10/train.jsonl
  --v10-dev data/fruit/sentence_v10/dev.jsonl
  --base-adapter "$base" --output "$out"
  --max-v2-rows 9000 --max-v10-edits 14000
  --min-articles "${V36_MIN_ARTICLES:-150}" --max-articles "${V36_MAX_ARTICLES:-400}"
  --max-input-tokens 512 --max-target-tokens 128
  --steps "${V36_STEPS:-50}" --save-steps "${V36_SAVE_STEPS:-25}" --resume-auto
)
if [[ "${V36_STRICT_TRANSFER:-1}" == "1" ]]; then
  train_args+=(--strict-transfer)
fi
if [[ "$stage" == prepare ]]; then
  "$py" -u -m span_editor.train_sentence_v36 "${train_args[@]}" --prepare-only
  echo "Review $out/manual_train_audit50.jsonl before training."
elif [[ "$stage" == train ]]; then
  mkdir -p "$out"
  "$py" -u -m span_editor.train_sentence_v36 "${train_args[@]}" \
    2>&1 | tee -a "$out/train.log"
elif [[ "$stage" == eval ]]; then
  test -s "$out/adapter/adapter_config.json" || {
    echo "Missing trained V36 adapter: $out/adapter" >&2; exit 2;
  }
  args=(
    --data data/fruit/span_v2/span_dev_v2.jsonl
    --split research/v25_frozen_development_split.json
    --inspected-predictions runs/span_v2_next100/predictions.jsonl
    --baseline-predictions runs/qwen14_v21_baseline_validation300/predictions.jsonl
    --adapter "$out/adapter" --output "$eval_out"
    --limit "${V36_LIMIT:-30}"
  )
  "$py" -u -m span_editor.evaluate_sentence_v36 "${args[@]}" --prepare-only
  "$py" -u -m span_editor.evaluate_sentence_v36 "${args[@]}" \
    2>&1 | tee -a "$eval_out.log"
else
  echo "Unknown V36_STAGE=$stage (use prepare, train, or eval)" >&2
  exit 2
fi
