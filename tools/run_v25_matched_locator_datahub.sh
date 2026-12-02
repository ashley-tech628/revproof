#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1

py=.venv_blackwell/bin/python
v2train=data/fruit/span_v2/span_train_v2.jsonl
v2dev=data/fruit/span_v2/span_dev_v2.jsonl
v10train=data/fruit/sentence_v10/train.jsonl
v10dev=data/fruit/sentence_v10/dev.jsonl
v2pred=runs/span_v2_next100/predictions.jsonl
oldpred=runs/locator_v16_colab_seen100_strict/predictions.jsonl
out=/tmp/revproof_v25_matched_locator
probe=/tmp/revproof_v25_matched_locator_seen100
for file in "$v2train" "$v2dev" "$v10train" "$v10dev" "$v2pred" "$oldpred"; do
    test -s "$file" || { echo "Missing required file: $file" >&2; exit 2; }
done

"$py" -m unittest tests.test_locator_v16 tests.test_locator_v25 tests.test_probe_candidates_v24 -q

if ! test -s "$out/model/config.json"; then
    "$py" -u -m span_editor.train_locator_v16 \
        --v2-train "$v2train" --v2-dev "$v2dev" \
        --v10-train "$v10train" --v10-dev "$v10dev" \
        --max-v2-rows 4000 --max-v10-edits 10000 --short-v10 \
        --output "$out" \
        2>&1 | tee /tmp/revproof_v25_matched_locator_train.log
fi

if ! test -s "$probe/predictions.jsonl"; then
    "$py" -u -m span_editor.probe_locator_v16 \
        --data "$v2dev" --v2-predictions "$v2pred" \
        --model-dir "$out/model" --max-rows 100 \
        --max-pairs 6 --max-candidates 16 --spans-per-pair 8 \
        --output "$probe" \
        2>&1 | tee /tmp/revproof_v25_matched_locator_seen100.log
fi

"$py" -u -m span_editor.compare_locator_v25 \
    --data "$v2dev" --v2-predictions "$v2pred" \
    --old-v16-predictions "$oldpred" \
    --new-v25-predictions "$probe/predictions.jsonl" \
    --max-rows 100 --output /tmp/revproof_v25_locator_comparison.json \
    2>&1 | tee /tmp/revproof_v25_locator_comparison.log

if cp /tmp/revproof_v25_locator_comparison.json \
      "$HOME/revproof_v25_locator_comparison.json" &&
   cp "$probe/predictions.jsonl" \
      "$HOME/revproof_v25_locator_seen100_predictions.jsonl"; then
    echo "Small diagnostic files saved in $HOME for review."
else
    echo "Could not back up diagnostics to home; files remain under /tmp." >&2
fi
