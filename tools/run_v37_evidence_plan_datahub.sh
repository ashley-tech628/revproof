#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"

python_bin=.venv_blackwell/bin/python
test -x "$python_bin"
test -s data/fruit/span_v2/span_dev_v2.jsonl
test -s research/v25_frozen_development_split.json
test -s runs/span_v2_next100/predictions.jsonl
test -s runs/qwen14_v21_baseline_validation300/predictions.jsonl
test -s runs/qwen14_v21_baseline_validation300/protocol.json

"$python_bin" -m unittest tests.test_evidence_plan_v37 -q
"$python_bin" -u -m span_editor.evaluate_evidence_plan_v37 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --split research/v25_frozen_development_split.json \
  --inspected-predictions runs/span_v2_next100/predictions.jsonl \
  --baseline-predictions runs/qwen14_v21_baseline_validation300/predictions.jsonl \
  --start 130 --limit 100 \
  --output runs/v37_evidence_plan_131_230

tar -czf "$HOME/v37_evidence_plan_131_230_review.tgz" \
  -C runs/v37_evidence_plan_131_230 \
  summary.json predictions.jsonl manual_review.csv protocol.json
echo "Review archive: $HOME/v37_evidence_plan_131_230_review.tgz"
