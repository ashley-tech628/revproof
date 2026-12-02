#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_v27_hf_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
.venv_blackwell/bin/python -u -m span_editor.diagnose_t5gemma_v29 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --split research/v25_frozen_development_split.json \
  --inspected-predictions runs/span_v2_next100/predictions.jsonl \
  --qwen-predictions runs/qwen14_v21_baseline_validation300/predictions.jsonl \
  --v28-predictions runs/v28_multiloc_validation100/predictions.jsonl \
  --v2-train data/fruit/span_v2/span_train_v2.jsonl \
  --adapter runs/t5gemma_v29_5k/adapter \
  --rows "${1:-3}" \
  2>&1 | tee runs/v29_t5gemma_diagnosis.log
