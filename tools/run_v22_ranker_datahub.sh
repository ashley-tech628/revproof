#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py=.venv_blackwell/bin/python
v2train=data/fruit/span_v2/span_train_v2.jsonl
v2dev=data/fruit/span_v2/span_dev_v2.jsonl
v10train=data/fruit/sentence_v10/train.jsonl
v10dev=data/fruit/sentence_v10/dev.jsonl
selector=runs/span_selector_v2/model
v2locator=runs/span_locator_v2/model
v16locator="${1:-runs/locator_v16_colab_pilot/model}"
if ! test -s "$v16locator/config.json"; then
    v16locator=/tmp/revproof_v21_locator_5k/model
fi
if ! test -s "$v16locator/config.json"; then
    v16locator=/tmp/revproof_v22_locator_5k/model
fi
v21=/tmp/revproof_v21_candidate5k/adapter
proposals=/tmp/revproof_v22_train_pool5k.jsonl
ranker=/tmp/revproof_v22_ranker5k

for file in "$v2train" "$v2dev" "$v10train" "$v10dev" \
    "$selector/config.json" "$v2locator/config.json" \
    runs/span_v2_next100/predictions.jsonl \
    runs/locator_v16_colab_seen100_strict/predictions.jsonl \
    research/v21_seen100_baseline.jsonl; do
    test -s "$file" || { echo "Missing required file: $file" >&2; exit 2; }
done

"$py" -m unittest tests.test_ranker_v22 tests.test_candidate_v21 tests.test_focused_v17 -q

if ! test -s "$v16locator/config.json"; then
    "$py" -u -m span_editor.train_locator_v16 \
        --v2-train "$v2train" --v2-dev "$v2dev" \
        --v10-train "$v10train" --v10-dev "$v10dev" \
        --max-v2-rows 2000 --max-v10-edits 3000 \
        --output /tmp/revproof_v22_locator_5k \
        2>&1 | tee /tmp/revproof_v22_locator_5k.log
fi
test -s "$v16locator/config.json" || { echo "V16 locator training did not produce a model" >&2; exit 2; }

if ! test -s "$proposals"; then
    resume=()
    test -e "${proposals}.partial" && resume+=(--resume)
    "$py" -u -m span_editor.propose_train_v22 \
        --v2-train "$v2train" --v2-dev "$v2dev" \
        --v10-train "$v10train" --v10-dev "$v10dev" \
        --selector "$selector" --v2-locator "$v2locator" \
        --v16-locator "$v16locator" \
        --v16-v2-rows 2000 --v16-v10-edits 3000 \
        --max-ranker-edits 5000 --max-candidates 8 \
        --output "$proposals" "${resume[@]}" \
        2>&1 | tee /tmp/revproof_v22_propose.log
fi

train_args=(
    --v2-train "$v2train" --v2-dev "$v2dev"
    --v10-train "$v10train" --v10-dev "$v10dev"
    --proposals "$proposals" --v16-v2-rows 2000 --v16-v10-edits 3000
    --max-ranker-edits 5000
    --max-length 384 --epochs 2 --output "$ranker"
)
if ! test -s "$ranker/model/config.json"; then
    "$py" -u -m span_editor.train_ranker_v22 "${train_args[@]}" --prepare-only
    "$py" -u -m span_editor.train_ranker_v22 "${train_args[@]}" \
        2>&1 | tee /tmp/revproof_v22_ranker_train.log
fi
cat "$ranker/train_metrics.json"

if ! test -s "$v21/adapter_config.json"; then
    echo "V21 adapter is absent. V22 proposal collection and ranker training are complete."
    echo "Generation evaluation is deferred until the V21 adapter is restored."
    exit 0
fi

out=/tmp/revproof_v22_ranker5k_seen20
if ! test -s "$out/summary.json"; then
    resume=()
    test -s "$out/predictions.jsonl" && resume+=(--resume)
    "$py" -u -m span_editor.evaluate_ranker_v22 \
        --data "$v2dev" \
        --v2-predictions runs/span_v2_next100/predictions.jsonl \
        --v16-predictions runs/locator_v16_colab_seen100_strict/predictions.jsonl \
        --baseline research/v21_seen100_baseline.jsonl \
        --adapter "$v21" --ranker "$ranker/model" \
        --max-rows 20 --max-candidates 4 --output "$out" \
        "${resume[@]}" 2>&1 | tee /tmp/revproof_v22_ranker5k_seen20.log
fi
cat "$out/summary.json"
