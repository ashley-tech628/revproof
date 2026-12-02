#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=${HF_HOME:-/tmp/revproof_qwen_cache}
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py=.venv_blackwell/bin/python
stage=${1:-check}
data_root=${V42_DATA_ROOT:-/tmp/revproof_v42_dataset}
train_dir="$data_root/train"
gold_dir="$data_root/gold_test"
prefix=article_pairs.update.diff.all.text.reference.tfrecords
gold="$gold_dir/$prefix"
converted=data/fruit/official_gold_v42
adapter=runs/v42_full_edit14
infer_context=${V42_INFER_MAX_INPUT:-1536}
full="runs/v42_gold_full_edit14_ctx${infer_context}"
local=runs/v42_gold_local_experts
fusion="runs/v42_gold_fusion_ctx${infer_context}"

download_one() {
  local object=$1 target=$2
  if test -s "$target"; then return; fi
  mkdir -p "$(dirname "$target")"
  if command -v gsutil >/dev/null 2>&1; then
    gsutil cp "gs://gresearch/FRUIT/dataset/$object" "$target.part"
  elif command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --connect-timeout 30 \
      "https://storage.googleapis.com/gresearch/FRUIT/dataset/$object" \
      -o "$target.part"
  else
    echo 'Install gsutil or curl to download official FRUIT files.' >&2
    exit 2
  fi
  test -s "$target.part"
  mv "$target.part" "$target"
}

case "$stage" in
  check)
    "$py" -m unittest tests.test_full_edit_v42 -q
    "$py" -m pip install -q 'tfrecord>=1.14,<2' 'rouge-score==0.1.2'
    echo 'V42 code and metric dependencies ready.'
    ;;
  download)
    for i in 0 1 2 3 4 5 6 7; do
      printf -v suffix '0000%d-of-00010' "$i"
      download_one "train/$prefix-$suffix" "$train_dir/$prefix-$suffix"
    done
    download_one "gold_test/$prefix" "$gold"
    echo "Official train shards and gold TFRecord downloaded to $data_root"
    ;;
  prepare)
    test -s "$gold" || { echo "Run download first: $gold missing" >&2; exit 2; }
    if test -s "$converted/manifest.json" && \
       test -s "$converted/inputonly.jsonl" && \
       test -s "$converted/inputlabels.jsonl"; then
      echo "Gold input already prepared at $converted"
      exit 0
    fi
    "$py" -u -m span_editor.prepare_gold_v42 \
      --gold-tfrecord "$gold" --output "$converted"
    ;;
  train)
    shards=()
    for i in 0 1 2 3 4 5 6 7; do
      printf -v suffix '0000%d-of-00010' "$i"
      p="$train_dir/$prefix-$suffix"
      test -s "$p" || { echo "Missing $p; run download first" >&2; exit 2; }
      shards+=("$p")
    done
    "$py" -u -m span_editor.train_full_edit_v42 \
      --train-shards "${shards[@]}" --output "$adapter" \
      --max-examples "${V42_MAX_EXAMPLES:-60000}" \
      --steps "${V42_STEPS:-12000}" --save-steps 100 --resume-auto \
      2>&1 | tee "${adapter}_train.log"
    ;;
  infer)
    test -s "$converted/inputonly.jsonl"
    test -s "$adapter/adapter/adapter_config.json"
    "$py" -u -m span_editor.evaluate_gold_v42 \
      --inputonly "$converted/inputonly.jsonl" \
      --adapter "$adapter/adapter" --output "$full" \
      --max-input-tokens "$infer_context" \
      2>&1 | tee "${full}.log"
    ;;
  score)
    test -s "$full/predictions.jsonl"
    "$py" -m span_editor.score_gold_v42 \
      --inputlabels "$converted/inputlabels.jsonl" \
      --predictions "$full/predictions.jsonl" \
      --output "$full/official_gold_metrics.json"
    ;;
  local)
    test -s "$converted/inputonly.jsonl"
    old_adapter=${V42_LOCAL_ADAPTER:-runs/qwen14_v21_adapter_backup/adapter}
    span=${V42_SPAN_LOCATOR:-}
    extra=()
    if test -n "$span"; then extra+=(--span-locator "$span"); fi
    "$py" -u -m span_editor.local_expert_v42 \
      --inputonly "$converted/inputonly.jsonl" \
      --selector runs/span_selector_v2/model \
      --v2-locator runs/span_locator_v2/model \
      --adapter "$old_adapter" --output "$local" \
      "${extra[@]}" 2>&1 | tee "${local}.log"
    ;;
  fuse)
    test -s "$local/candidates.jsonl"
    "$py" -m span_editor.fuse_experts_v42 \
      --inputonly "$converted/inputonly.jsonl" \
      --full-rows "$full/completed_rows" \
      --local-candidates "$local/candidates.jsonl" \
      --output "$fusion" --policy invalid_only
    "$py" -m span_editor.score_gold_v42 \
      --inputlabels "$converted/inputlabels.jsonl" \
      --predictions "$fusion/predictions.jsonl" \
      --output "$fusion/official_gold_metrics.json"
    ;;
  *)
    echo 'Usage: bash tools/run_v42_official_gold_datahub.sh check|download|prepare|train|infer|score|local|fuse' >&2
    exit 2
    ;;
esac
