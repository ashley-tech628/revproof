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
for file in "$v2train" "$v2dev" "$v10train" "$v10dev" \
    runs/span_v2_next100/predictions.jsonl \
    runs/locator_v16_colab_seen100_strict/predictions.jsonl; do
    test -s "$file" || { echo "Missing $file" >&2; exit 2; }
done
"$py" -m unittest tests.test_candidate_v21 tests.test_focused_v17 tests.test_focused_v19 -q

locator="${1:-runs/locator_v16_colab_pilot/model}"
if ! test -s "$locator/config.json"; then
    locator=/tmp/revproof_v21_locator_5k/model
    if ! test -s "$locator/config.json"; then
        "$py" -u -m span_editor.train_locator_v16 \
            --v2-train "$v2train" --v2-dev "$v2dev" \
            --v10-train "$v10train" --v10-dev "$v10dev" \
            --max-v2-rows 2000 --max-v10-edits 3000 \
            --output /tmp/revproof_v21_locator_5k \
            2>&1 | tee /tmp/revproof_v21_locator_5k.log
    fi
fi

proposals=/tmp/revproof_v21_train_proposals_5k.jsonl
if ! test -s "$proposals"; then
    "$py" -u -m span_editor.propose_train_v21 \
        --v2-train "$v2train" --v10-train "$v10train" \
        --model-dir "$locator" --max-v2-rows 2000 --max-v10-edits 3000 \
        --output "$proposals" \
        2>&1 | tee /tmp/revproof_v21_proposals_5k.log
fi

out=/tmp/revproof_v21_candidate5k
train_args=(
    --v2-train "$v2train" --v2-dev "$v2dev"
    --v10-train "$v10train" --v10-dev "$v10dev"
    --train-proposals "$proposals"
    --max-v2-rows 2000 --max-v10-edits 3000
    --max-proposals 3 --max-planned-steps 4000
    --save-steps 100 --resume-auto --logging-steps 50
    --output "$out"
)
if ! test -s "$out/adapter/adapter_config.json"; then
    "$py" -u -m span_editor.train_candidate_v21 "${train_args[@]}" --prepare-only
    "$py" -u -m span_editor.train_candidate_v21 "${train_args[@]}" \
        2>&1 | tee /tmp/revproof_v21_candidate5k_train.log
fi

eval_out=/tmp/revproof_v21_candidate5k_seen20
if ! test -s "$eval_out/summary.json"; then
    resume=()
    test -s "$eval_out/predictions.jsonl" && resume+=(--resume)
    "$py" -u -m span_editor.evaluate_focused_v17 \
        --model Qwen/Qwen3-14B \
        --data "$v2dev" \
        --v2-predictions runs/span_v2_next100/predictions.jsonl \
        --v16-predictions runs/locator_v16_colab_seen100_strict/predictions.jsonl \
        --adapter "$out/adapter" --candidate-order v2 \
        --max-rows 20 --max-candidates 4 --output "$eval_out" \
        "${resume[@]}" 2>&1 | tee /tmp/revproof_v21_candidate5k_seen20.log
fi
cat "$eval_out/summary.json"
