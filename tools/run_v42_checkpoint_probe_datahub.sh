#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=${HF_HOME:-/tmp/revproof_qwen_cache}
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1

n=${1:-50}
context_limit=${2:-1024}
requested_checkpoint=${3:-}
py=.venv_blackwell/bin/python
root=${V42_DATA_ROOT:-/tmp/revproof_v42_dataset}
name=article_pairs.update.diff.all.text.reference.tfrecords-00009-of-00010
dev="$root/train/$name"

if pgrep -f '[s]pan_editor.train_full_edit_v42' >/dev/null; then
  echo 'V42 training is still running. Wait until it stops before loading the probe model.' >&2
  exit 2
fi

"$py" -m unittest tests.test_checkpoint_probe_v42 -q
"$py" -c 'import rouge_score, tfrecord'
if ! test -s "$dev"; then
  mkdir -p "$(dirname "$dev")"
  if command -v gsutil >/dev/null 2>&1; then
    gsutil cp "gs://gresearch/FRUIT/dataset/train/$name" "$dev.part"
  else
    curl -fL --retry 3 --connect-timeout 30 \
      "https://storage.googleapis.com/gresearch/FRUIT/dataset/train/$name" \
      -o "$dev.part"
  fi
  test -s "$dev.part"
  mv "$dev.part" "$dev"
fi

checkpoint=$("$py" - <<'PY'
from pathlib import Path
from span_editor.train_sentence_v36 import complete_checkpoint
_, latest = complete_checkpoint(Path('runs/v42_full_edit14/trainer_state'))
if latest is None:
    raise SystemExit('No complete V42 checkpoint yet')
print(latest.name)
PY
)
if test -n "$requested_checkpoint"; then
  checkpoint="checkpoint-${requested_checkpoint#checkpoint-}"
fi
out="runs/v42_dev_probe_${checkpoint}_n${n}_ctx${context_limit}"
baseline="runs/v42_dev_probe_${checkpoint}_n${n}"
paired=()
if test "$context_limit" -gt 1024 && test -s "$baseline/protocol.json"; then
  paired+=(--baseline-output "$baseline")
fi
"$py" -u -m span_editor.probe_checkpoint_v42 \
  --dev-shard "$dev" --training-output runs/v42_full_edit14 \
  --checkpoint "runs/v42_full_edit14/trainer_state/$checkpoint" \
  --n "$n" --max-input-tokens "$context_limit" --output "$out" \
  "${paired[@]}" 2>&1 | tee "${out}.log"
echo "Review: $out/summary.json"
