#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_v27_hf_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py=.venv_blackwell/bin/python
training=/tmp/revproof_v29_t5gemma5k
persistent=runs/t5gemma_v29_5k
evaluation=runs/v29_t5gemma_frozen100
stop_after=${1:-30}

for file in data/fruit/span_v2/span_train_v2.jsonl \
            data/fruit/span_v2/span_dev_v2.jsonl \
            data/fruit/sentence_v10/train.jsonl \
            research/v25_frozen_development_split.json \
            runs/span_v2_next100/predictions.jsonl \
            runs/qwen14_v21_baseline_validation300/predictions.jsonl \
            runs/v28_multiloc_validation100/predictions.jsonl; do
  test -s "$file" || { echo "Missing $file" >&2; exit 2; }
done

"$py" -m unittest tests.test_t5gemma_v29 -q

train_args=(
  --v2-train data/fruit/span_v2/span_train_v2.jsonl
  --v10-train data/fruit/sentence_v10/train.jsonl
  --v2-dev data/fruit/span_v2/span_dev_v2.jsonl
  --max-v2-rows 2000 --max-v10-edits 3000
  --output "$training" --resume-auto
)
if test -s "$persistent/adapter/adapter_config.json" && \
   test -s "$persistent/protocol.json"; then
  echo "Using persistent V29 adapter: $persistent/adapter"
  adapter="$persistent/adapter"
else
  "$py" -u -m span_editor.train_t5gemma_v29 "${train_args[@]}" --prepare-only
  "$py" -u -m span_editor.train_t5gemma_v29 "${train_args[@]}" \
    2>&1 | tee /tmp/revproof_v29_t5gemma5k_train.log
  mkdir -p "$persistent/adapter"
  cp -a "$training/adapter/." "$persistent/adapter/"
  cp "$training/protocol.json" "$training/train_metrics.json" "$persistent/"
  adapter="$persistent/adapter"
fi

eval_args=(
  --data data/fruit/span_v2/span_dev_v2.jsonl
  --split research/v25_frozen_development_split.json
  --inspected-predictions runs/span_v2_next100/predictions.jsonl
  --qwen-predictions runs/qwen14_v21_baseline_validation300/predictions.jsonl
  --v28-predictions runs/v28_multiloc_validation100/predictions.jsonl
  --adapter "$adapter"
  --max-rows 100 --stop-after "$stop_after" --output "$evaluation"
)
"$py" -u -m span_editor.evaluate_t5gemma_v29 "${eval_args[@]}" --prepare-only
"$py" -u -m span_editor.evaluate_t5gemma_v29 "${eval_args[@]}" \
  2>&1 | tee "${evaluation}.log"
