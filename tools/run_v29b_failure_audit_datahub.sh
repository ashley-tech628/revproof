#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
py=.venv_blackwell/bin/python
"$py" -m unittest tests.test_audit_v29b_failures -q
"$py" -u -m span_editor.audit_v29b_failures \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --split research/v25_frozen_development_split.json \
  --inspected-predictions runs/span_v2_next100/predictions.jsonl \
  --qwen-predictions runs/qwen14_v21_baseline_validation300/predictions.jsonl \
  --v28-predictions runs/v28_multiloc_validation100/predictions.jsonl \
  --v29b-predictions runs/v29b_t5gemma_frozen100/predictions.jsonl \
  --output runs/v29b_failure_audit30
