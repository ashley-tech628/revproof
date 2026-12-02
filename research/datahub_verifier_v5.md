# V5 relation verifier pilot on DataHub

The v4 edit-only generator remains the candidate writer. A separate
RoBERTa cross-encoder scores `(old sentence, proposed sentence, cited
evidence)`. Training positives are FRUIT silver edits paired with their cited
evidence. For tabular evidence, the trainer creates controlled negatives by
substituting a value from another column or swapping two column values while
leaving the proposed sentence fixed. This tests field binding as well as
value overlap. A mechanical check runs before the learned score. The score is
not a factual entailment guarantee.

Training uses only `train.jsonl`; the candidate diagnostic uses the already
inspected `seen20` predictions. The frozen next 100 IDs remain unused during
this pilot. Model training writes no intermediate optimizer checkpoints to the
workspace. It saves one final model, about the size of RoBERTa base. Verify
that the course workspace has room before training.

```bash
cd ~/revproof
unzip -o ~/revproof_sentence_verifier_v5.zip -d ~/revproof
.venv_blackwell/bin/python -m unittest tests.test_span_editor_v4 -q
.venv_blackwell/bin/python -u -m span_editor.verifier_v5 prepare \
  --train data/fruit/sentence_v4/train.jsonl \
  --dev data/fruit/sentence_v4/dev.jsonl \
  --max-train-rows 12000
```

Check that `positive` and `wrong_column_value` each exceed 100. The
preparation step uses no GPU. If it fails, keep its full output and inspect
the data path or label counts before starting training.

```bash
cd ~/revproof
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
.venv_blackwell/bin/python -u -m span_editor.verifier_v5 train \
  --train data/fruit/sentence_v4/train.jsonl \
  --dev data/fruit/sentence_v4/dev.jsonl \
  --max-train-rows 12000 --max-steps 600 \
  --output runs/sentence_verifier_v5 \
  2>&1 | tee runs/sentence_verifier_v5.log
test -s runs/sentence_verifier_v5/model/config.json
cat runs/sentence_verifier_v5/train_summary.json
```

The held-out train-ID report checks only silver and synthetic labels. It
cannot measure whether real proposed edits are factually supported.

```bash
cd ~/revproof
set -o pipefail
test -s runs/sentence_v4_edit1000_seen20/predictions.jsonl
.venv_blackwell/bin/python -u -m span_editor.verifier_v5 diagnose \
  --predictions runs/sentence_v4_edit1000_seen20/predictions.jsonl \
  --model-dir runs/sentence_verifier_v5/model \
  --threshold 0.8 \
  --output runs/sentence_verifier_v5_seen20.json \
  2>&1 | tee runs/sentence_verifier_v5_seen20.log
```

Inspect `counts` and individual `rows` in the output. The 0.8 threshold is
fixed in advance and must not be tuned to these 20 seen labels. Audit
relation and time errors manually, including cases 8170373, 1513973, and
36479340. Compare how many correct modifications survive and how many wrong
ones are rejected. Escalate to a fresh dev slice only if this pilot is
plausible under blind factual review; then report silver exact, changed
fraction, numeric subgroup, and human support rate together.
