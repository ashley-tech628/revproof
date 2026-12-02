#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
py=.venv_blackwell/bin/python
for file in data/fruit/span_v2/span_train_v2.jsonl \
            data/fruit/span_v2/span_dev_v2.jsonl \
            data/fruit/sentence_v10/train.jsonl \
            data/fruit/sentence_v10/dev.jsonl \
            research/v25_frozen_development_split.json \
            runs/span_v2_next100/predictions.jsonl; do
  test -s "$file" || { echo "Missing $file" >&2; exit 2; }
done
"$py" -m unittest tests.test_v35_fact_plan -q
"$py" -u -m span_editor.audit_fact_plan_v35 \
  --v2-train data/fruit/span_v2/span_train_v2.jsonl \
  --v10-train data/fruit/sentence_v10/train.jsonl \
  --v2-dev data/fruit/span_v2/span_dev_v2.jsonl \
  --v10-dev data/fruit/sentence_v10/dev.jsonl \
  --split research/v25_frozen_development_split.json \
  --inspected-predictions runs/span_v2_next100/predictions.jsonl \
  --output runs/v35_fact_audit \
  2>&1 | tee runs/v35_fact_audit.log
