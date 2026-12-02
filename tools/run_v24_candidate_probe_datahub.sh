#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
py=.venv_blackwell/bin/python
proposals=/tmp/revproof_v22_train_pool5k.jsonl
manifest=/tmp/revproof_v22_train_pool5k.manifest.json
backup="$HOME/revproof_v22_proposal_pool_backup.tgz"
if { ! test -s "$proposals" || ! test -s "$manifest"; } && test -s "$backup"; then
    tar -xzf "$backup" -C /tmp
fi
for file in "$proposals" "$manifest" \
    data/fruit/span_v2/span_train_v2.jsonl \
    data/fruit/span_v2/span_dev_v2.jsonl \
    data/fruit/sentence_v10/train.jsonl \
    data/fruit/sentence_v10/dev.jsonl \
    runs/span_v2_next100/predictions.jsonl \
    runs/locator_v16_colab_seen100_strict/predictions.jsonl; do
    test -s "$file" || { echo "Missing required file: $file" >&2; exit 2; }
done
"$py" -m unittest tests.test_probe_candidates_v24 -q
"$py" -u -m span_editor.probe_candidates_v24 \
    --v2-train data/fruit/span_v2/span_train_v2.jsonl \
    --v2-dev data/fruit/span_v2/span_dev_v2.jsonl \
    --v10-train data/fruit/sentence_v10/train.jsonl \
    --v10-dev data/fruit/sentence_v10/dev.jsonl \
    --train-proposals "$proposals" \
    --v2-predictions runs/span_v2_next100/predictions.jsonl \
    --v16-predictions runs/locator_v16_colab_seen100_strict/predictions.jsonl \
    --max-dev-rows 100 --max-candidates 8 \
    --output /tmp/revproof_v24_candidate_probe \
    2>&1 | tee /tmp/revproof_v24_candidate_probe.log
