#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/revproof"
export HF_HOME=/tmp/revproof_qwen_cache
export TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1

py=.venv_blackwell/bin/python
proposals=/tmp/revproof_v22_train_pool5k.jsonl
manifest=/tmp/revproof_v22_train_pool5k.manifest.json
backup="$HOME/revproof_v22_proposal_pool_backup.tgz"
out=/tmp/revproof_v23_anchor_ranker5k

if { ! test -s "$proposals" || ! test -s "$manifest"; } && test -s "$backup"; then
    tar -xzf "$backup" -C /tmp
fi
for file in "$proposals" "$manifest" \
    data/fruit/span_v2/span_train_v2.jsonl \
    data/fruit/span_v2/span_dev_v2.jsonl \
    data/fruit/sentence_v10/train.jsonl \
    data/fruit/sentence_v10/dev.jsonl; do
    test -s "$file" || { echo "Missing required file: $file" >&2; exit 2; }
done

# The proposal collection was expensive; retain a persistent backup first.
if ! test -s "$backup"; then
    backup_tmp="${backup}.partial"
    if tar -czf "$backup_tmp" -C /tmp \
        revproof_v22_train_pool5k.jsonl \
        revproof_v22_train_pool5k.manifest.json; then
        mv "$backup_tmp" "$backup"
        ls -lh "$backup"
    else
        rm -f "$backup_tmp"
        echo "Backup failed (possibly home quota); download proposal files before the next pod reset." >&2
    fi
fi

"$py" -m unittest tests.test_ranker_v22 tests.test_ranker_v23 -q

args=(
    --v2-train data/fruit/span_v2/span_train_v2.jsonl
    --v2-dev data/fruit/span_v2/span_dev_v2.jsonl
    --v10-train data/fruit/sentence_v10/train.jsonl
    --v10-dev data/fruit/sentence_v10/dev.jsonl
    --proposals "$proposals"
    --v16-v2-rows 2000 --v16-v10-edits 3000
    --max-ranker-edits 5000 --max-length 384 --epochs 2
    --gold-anchor --output "$out"
)
"$py" -u -m span_editor.train_ranker_v22 "${args[@]}" --prepare-only
if ! test -s "$out/model/config.json"; then
    "$py" -u -m span_editor.train_ranker_v22 "${args[@]}" \
        2>&1 | tee /tmp/revproof_v23_anchor_ranker5k.log
fi
cat "$out/train_metrics.json"
