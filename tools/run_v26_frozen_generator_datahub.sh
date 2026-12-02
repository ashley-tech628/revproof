#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py=.venv_blackwell/bin/python
data=data/fruit/span_v2/span_dev_v2.jsonl
split=research/v25_frozen_development_split.json
seen=runs/span_v2_next100/predictions.jsonl
selector=runs/span_selector_v2/model
v2=runs/span_locator_v2/model
out=runs/qwen14_v21_baseline_validation300

for file in "$data" "$split" "$seen" "$selector/config.json" "$v2/config.json"; do
    test -s "$file" || { echo "Missing required file: $file" >&2; exit 2; }
done
"$py" -m unittest tests.test_generator_v26 tests.test_locator_v25 -q

ready_adapter() {
    test -s "$(dirname "$1")/protocol.json" &&
    test -s "$1/adapter_config.json" &&
    { test -s "$1/adapter_model.safetensors" || test -s "$1/adapter_model.bin"; }
}

adapter="${1:-}"
if test -z "$adapter"; then
    for candidate in \
        runs/qwen14_v21_adapter_backup/adapter \
        /tmp/revproof_v21_candidate5k/adapter; do
        if ready_adapter "$candidate"; then adapter="$candidate"; break; fi
    done
fi
if test -z "$adapter"; then
    echo "Trained V21 Qwen3-14B adapter missing; rebuilding it with the existing V21 runner."
    bash tools/run_v21_candidate_datahub.sh
    adapter=/tmp/revproof_v21_candidate5k/adapter
fi
ready_adapter "$adapter" || { echo "V21 adapter is incomplete: $adapter" >&2; exit 2; }

span="${2:-}"
if test -z "$span"; then
    for candidate in \
        runs/locator_v16_colab_pilot/model \
        /tmp/revproof_v21_locator_5k/model \
        /tmp/revproof_v22_locator_5k/model; do
        if test -s "$candidate/config.json"; then span="$candidate"; break; fi
    done
fi
if test -z "$span"; then
    echo "V16 span locator missing; rebuilding the original 2k+3k baseline."
    .venv_blackwell/bin/python -u -m span_editor.train_locator_v16 \
        --v2-train data/fruit/span_v2/span_train_v2.jsonl \
        --v2-dev "$data" \
        --v10-train data/fruit/sentence_v10/train.jsonl \
        --v10-dev data/fruit/sentence_v10/dev.jsonl \
        --max-v2-rows 2000 --max-v10-edits 3000 \
        --output /tmp/revproof_v26_baseline_locator
    span=/tmp/revproof_v26_baseline_locator/model
fi

# The LoRA adapter is small compared with a full Qwen checkpoint.
if test "$adapter" = /tmp/revproof_v21_candidate5k/adapter &&
   ! ready_adapter runs/qwen14_v21_adapter_backup/adapter; then
    mkdir -p runs/qwen14_v21_adapter_backup
    mkdir -p runs/qwen14_v21_adapter_backup/adapter
    if cp -a "$adapter/." runs/qwen14_v21_adapter_backup/adapter/ &&
       cp "$(dirname "$adapter")/protocol.json" \
          runs/qwen14_v21_adapter_backup/protocol.json; then
        adapter=runs/qwen14_v21_adapter_backup/adapter
        echo "Saved V21 adapter under $HOME/revproof/runs/qwen14_v21_adapter_backup."
    else
        echo "Could not back up V21 adapter to home; continuing from /tmp." >&2
    fi
fi

args=(
    --data "$data" --split "$split" --inspected-predictions "$seen"
    --selector "$selector" --v2-locator "$v2" --span-locator "$span"
    --adapter "$adapter" --max-candidates 8 --output "$out"
)
"$py" -u -m span_editor.evaluate_generator_v26 "${args[@]}" --prepare-only
"$py" -u -m span_editor.evaluate_generator_v26 "${args[@]}" \
    2>&1 | tee runs/qwen14_v21_baseline_validation300.log
cat "$out/summary.json"
