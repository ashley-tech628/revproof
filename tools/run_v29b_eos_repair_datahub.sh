#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_v27_hf_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py=.venv_blackwell/bin/python
parent=runs/t5gemma_v29_5k/adapter
training=/tmp/revproof_v29b_eos200
persistent=runs/t5gemma_v29b_eos200
evaluation=runs/v29b_t5gemma_frozen100
stop_after=${1:-3}

for file in "$parent/adapter_config.json" "$parent/adapter_model.safetensors" \
            data/fruit/span_v2/span_train_v2.jsonl \
            data/fruit/span_v2/span_dev_v2.jsonl \
            data/fruit/sentence_v10/train.jsonl \
            research/v25_frozen_development_split.json \
            runs/span_v2_next100/predictions.jsonl \
            runs/qwen14_v21_baseline_validation300/predictions.jsonl \
            runs/v28_multiloc_validation100/predictions.jsonl; do
  test -s "$file" || { echo "Missing $file" >&2; exit 2; }
done

"$py" -m unittest tests.test_t5gemma_v29b tests.test_t5gemma_v29 -q
train_args=(
  --v2-train data/fruit/span_v2/span_train_v2.jsonl
  --v10-train data/fruit/sentence_v10/train.jsonl
  --v2-dev data/fruit/span_v2/span_dev_v2.jsonl
  --parent-adapter "$parent" --output "$training"
  --max-steps 200 --resume-auto
)
if test -s "$persistent/adapter/adapter_config.json" && \
   test -s "$persistent/protocol.json"; then
  echo "Using persistent EOS-repaired adapter: $persistent/adapter"
else
  "$py" -u -m span_editor.train_t5gemma_v29b "${train_args[@]}" --prepare-only
  "$py" -u -m span_editor.train_t5gemma_v29b "${train_args[@]}" \
    2>&1 | tee /tmp/revproof_v29b_eos200_train.log
  mkdir -p "$persistent/adapter"
  cp -a "$training/adapter/." "$persistent/adapter/"
  cp "$training/protocol.json" "$training/train_metrics.json" "$persistent/"
fi
eval_args=(
  --data data/fruit/span_v2/span_dev_v2.jsonl
  --split research/v25_frozen_development_split.json
  --inspected-predictions runs/span_v2_next100/predictions.jsonl
  --qwen-predictions runs/qwen14_v21_baseline_validation300/predictions.jsonl
  --v28-predictions runs/v28_multiloc_validation100/predictions.jsonl
  --adapter "$persistent/adapter" --max-rows 100
  --stop-after "$stop_after" --output "$evaluation"
)
"$py" -u -m span_editor.evaluate_t5gemma_v29 "${eval_args[@]}" --prepare-only
"$py" -u -m span_editor.evaluate_t5gemma_v29 "${eval_args[@]}" \
  2>&1 | tee "${evaluation}.log"
