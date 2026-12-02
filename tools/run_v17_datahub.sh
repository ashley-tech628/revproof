#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"

export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py=.venv_blackwell/bin/python
out=runs/focused_v17_datahub_5k
v2=data/fruit/span_v2/span_train_v2.jsonl
dev=data/fruit/span_v2/span_dev_v2.jsonl
v10=data/fruit/sentence_v10/train.jsonl
v10dev=data/fruit/sentence_v10/dev.jsonl
prior=runs/span_v2_next100/predictions.jsonl
v16=runs/locator_v16_colab_seen100_strict/predictions.jsonl

for path in "$py" "$v2" "$dev" "$v10" "$v10dev" "$prior" "$v16"; do
  if ! test -s "$path"; then
    echo "Missing required file: $path" >&2
    exit 1
  fi
done

"$py" - <<'PY'
import json
from pathlib import Path
import torch, transformers, peft, bitsandbytes
from span_editor.common import sha256
from span_editor.locator_v16 import positive_reference
from span_editor.v2_data import load

assert torch.cuda.is_available(), "CUDA GPU not available"
free, total = torch.cuda.mem_get_info()
print("GPU:", torch.cuda.get_device_name(0), f"{free/2**30:.1f}/{total/2**30:.1f} GiB free/total")
dev = Path("data/fruit/span_v2/span_dev_v2.jsonl")
assert sha256(dev) == "2f936e89ae8e998d65d0cbc2ea97dad5aaf4693d7b58021cfc181fa9aa7cb09e", "Different paired dev file"
prior = [json.loads(x) for x in Path("runs/span_v2_next100/predictions.jsonl").read_text(encoding="utf-8").splitlines()]
v16 = [json.loads(x) for x in Path("runs/locator_v16_colab_seen100_strict/predictions.jsonl").read_text(encoding="utf-8").splitlines()]
assert len(prior) >= 20 and len(v16) >= 20
assert all(a["id"] == b["id"] for a, b in zip(prior[:100], v16[:100])), "V2 and V16 IDs differ"
print("Paired V2/V16 predictions:", min(len(prior), len(v16)))
dev_rows = {r["id"]: r for r in load(dev, "dev")}
support = sum(any(positive_reference(dev_rows[x["id"]], i)
                  for i in dev_rows[x["id"]]["reference_ids"])
              for x in prior[:100])
print("Silver cited-reference surface support, first 100:", support)
print("Libraries:", torch.__version__, transformers.__version__, peft.__version__)
PY

"$py" -m unittest tests.test_focused_v17 tests.test_locator_v16 -q
mkdir -p runs

if test -s "$out/adapter/adapter_config.json"; then
  echo "Existing V17 5k adapter found; skipping training."
else
  "$py" -u -m span_editor.train_focused_v17 \
    --v2-train "$v2" --v2-dev "$dev" \
    --v10-train "$v10" --v10-dev "$v10dev" \
    --max-v2-rows 2000 --max-v10-edits 3000 \
    --max-planned-steps 1000 \
    --output "$out" \
    2>&1 | tee "${out}_train.log"
fi

for order in v2 v16; do
  dest="runs/focused_v17_datahub_5k_${order}first_seen20"
  "$py" -u -m span_editor.evaluate_focused_v17 \
    --data "$dev" --v2-predictions "$prior" --v16-predictions "$v16" \
    --adapter "$out/adapter" --max-rows 20 --max-candidates 4 \
    --candidate-order "$order" --output "$dest" \
    2>&1 | tee "${dest}.log"
done

tar -czf "$HOME/revproof_v17_datahub_5k_review.tgz" \
  "$out/protocol.json" "$out/train_metrics.json" "$out/adapter" \
  runs/focused_v17_datahub_5k_v2first_seen20/summary.json \
  runs/focused_v17_datahub_5k_v2first_seen20/predictions.jsonl \
  runs/focused_v17_datahub_5k_v16first_seen20/summary.json \
  runs/focused_v17_datahub_5k_v16first_seen20/predictions.jsonl
ls -lh "$HOME/revproof_v17_datahub_5k_review.tgz"
