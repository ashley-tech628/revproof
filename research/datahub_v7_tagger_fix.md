# V7 tagger fix after inspecting the first 20 predictions

The first tagger reached `gold_covered_with_reference=13/20`, but
`exact_gold_masks_any_pair=0/20` and numeric coverage `0/2`. Individual
predictions often masked additional words or the final period. Several
evidence candidates produced nearly identical masks. A large infiller run
with these boundaries would not be a useful test of the architecture.

This patch adds conservative same-sentence, wrong-evidence negatives to
the tagger, trains for about two epochs instead of half an epoch, reduces the
positive token weight, and calibrates the threshold using held-out training
IDs. Development labels are not used to choose the threshold. The selected
threshold is saved in `calibration.json` and read automatically by the
tagger probe and final evaluator. The infiller is unchanged in its target
format; it has not been trained yet.

Upload `revproof_v7_tagger_fix.zip` to `/home/xil277/`, then run:

```bash
cd ~/revproof
unzip -o ~/revproof_v7_tagger_fix.zip -d ~/revproof
.venv_blackwell/bin/python -m unittest tests.test_span_editor_v7 -q
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
.venv_blackwell/bin/python -u -m span_editor.train_tagger_v7 \
  --train data/fruit/sentence_v4/train.jsonl \
  --dev data/fruit/sentence_v4/dev.jsonl \
  --selector-run runs/sentence_selector_v4 \
  --max-train-rows 12000 --max-steps 4000 \
  --positive-weight 4 --held-every 10 \
  --output runs/sentence_tagger_v7b \
  2>&1 | tee runs/sentence_tagger_v7b.log
cat runs/sentence_tagger_v7b/calibration.json
.venv_blackwell/bin/python -u -m span_editor.probe_tagger_v7 \
  --data data/fruit/sentence_v4/dev.jsonl \
  --candidate-predictions runs/sentence_v4_edit1000_seen20/predictions.jsonl \
  --tagger runs/sentence_tagger_v7b/model \
  --output runs/sentence_tagger_v7b_seen20.json \
  2>&1 | tee runs/sentence_tagger_v7b_seen20.log
```

Do not train the large infiller yet. Compare the new probe with the original:

- `gold_covered_with_reference`: initial 13/20; at least 12/20 remains a
  necessary candidate-recall gate.
- `exact_gold_masks_any_pair`: initial 0/20; it must rise to show improved
  boundary precision.
- `numeric_gold_covered_with_reference`: initial 0/2. One numeric case has
  no silver cited evidence in the saved selector pairs, so this statistic
  cannot exceed 1/2 on these pairs. At least the reachable numeric case
  should be covered.
- Read `selected_threshold`, held-train token F1 and false distractor edits
  from `calibration.json`. These are diagnostics, not factual-support scores.

If the new tagger still cannot delimit spans, revise location training or
use a different generation representation before spending GPU time on the
infiller. Do not run the frozen 100 while choosing the architecture.
