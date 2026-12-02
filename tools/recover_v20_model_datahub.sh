#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

case "${1:-}" in
    qwen14) model=Qwen/Qwen3-14B; name=qwen14 ;;
    nemo) model=mistralai/Mistral-Nemo-Instruct-2407; name=nemo ;;
    *) echo "Usage: bash tools/recover_v20_model_datahub.sh qwen14|nemo" >&2; exit 2 ;;
esac

py=.venv_blackwell/bin/python
old_out="/tmp/revproof_v20_${name}_5k"
if test -s "$old_out/adapter/adapter_config.json"; then
    out="$old_out"
    echo "Completed original adapter found: $out"
else
    out="/tmp/revproof_v20_${name}_5k_resumable"
    echo "Original V20 had no periodic checkpoint. Using resumable output: $out"
fi

for file in \
    data/fruit/span_v2/span_train_v2.jsonl \
    data/fruit/span_v2/span_dev_v2.jsonl \
    data/fruit/sentence_v10/train.jsonl \
    data/fruit/sentence_v10/dev.jsonl \
    runs/span_v2_next100/predictions.jsonl \
    runs/locator_v16_colab_seen100_strict/predictions.jsonl; do
    test -s "$file"
done
"$py" -m unittest tests.test_focused_v17 tests.test_focused_v19 -q

if ! test -s "$out/adapter/adapter_config.json"; then
    "$py" -u -m span_editor.train_model_swap_v20 \
        --model "$model" \
        --v2-train data/fruit/span_v2/span_train_v2.jsonl \
        --v2-dev data/fruit/span_v2/span_dev_v2.jsonl \
        --v10-train data/fruit/sentence_v10/train.jsonl \
        --v10-dev data/fruit/sentence_v10/dev.jsonl \
        --max-v2-rows 2000 --max-v10-edits 3000 \
        --max-variants 1 --max-planned-steps 1100 \
        --save-steps 100 --resume-auto --logging-steps 50 \
        --output "$out" \
        2>&1 | tee "/tmp/revproof_v20_${name}_resumable_train.log"
fi

eval_out="${out}_seen20"
if test -s "$eval_out/summary.json"; then
    cat "$eval_out/summary.json"
    exit 0
fi
eval_args=()
if test -s "$eval_out/predictions.jsonl"; then
    eval_args+=(--resume)
fi
"$py" -u -m span_editor.evaluate_focused_v17 \
    --model "$model" \
    --data data/fruit/span_v2/span_dev_v2.jsonl \
    --v2-predictions runs/span_v2_next100/predictions.jsonl \
    --v16-predictions runs/locator_v16_colab_seen100_strict/predictions.jsonl \
    --adapter "$out/adapter" --candidate-order v2 \
    --max-rows 20 --max-candidates 4 --output "$eval_out" \
    "${eval_args[@]}" \
    2>&1 | tee "/tmp/revproof_v20_${name}_resumable_seen20.log"
cat "$eval_out/summary.json"
