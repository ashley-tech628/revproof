# DataHub: cross-fitted evidence-conditioned sentence editor v4

This experiment tests an architectural change, not an assured accuracy gain.
V4 trains `google/flan-t5-xl` to output `KEEP` or `EDIT: <complete sentence>`
from a source sentence and one selected evidence item. A deterministic plan
applies that sentence while copying every other sentence. Cross-fitted
selectors supply realistic training mistakes; a separate selector trained on
all training rows is used at inference. Mechanical checks reject newly
invented numbers, missing named words, some table-field errors, and broad
rewrites. They **do not prove semantic entailment**. Human audit remains
required.

The v4 training converter retains reference-labelled **single-sentence**
edits up to 800 characters, including examples discarded by the v2 80-char
span filter. It does not include multi-sentence or insertion-only articles,
and its final count must be read from the generated manifest. It uses the
publisher's silver reference markers, which can be noisy. The same later-
period gold test remains untouched. The v2/v4 comparison uses the already
frozen, still-uninspected 100 IDs in
`results/span_v2_frozen_dev/next_dev_100_v3_frozen.json`.

Run in a **DataHub GPU pod terminal**. Upload
`revproof_sentence_editor_v4.zip` into `~` with JupyterLab first. Keep the
existing `.venv_blackwell`, official `data/fruit/train_00000.jsonl` through
`train_00008.jsonl`, `dev_00009.jsonl`, and v2 trained weights.

## 1. Install code and convert broader training data

```bash
cd ~/revproof
unzip -o ~/revproof_sentence_editor_v4.zip -d ~/revproof
test -x .venv_blackwell/bin/python
.venv_blackwell/bin/python -m unittest tests.test_span_editor_v4 -v
nvidia-smi
df -h . /tmp
test -s data/fruit/train_00000.jsonl
test -s data/fruit/train_00008.jsonl
test -s data/fruit/dev_00009.jsonl
mkdir -p runs
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false

.venv_blackwell/bin/python -u -m span_editor.v4_data \
  --train data/fruit/train_0000[0-8].jsonl \
  --dev data/fruit/dev_00009.jsonl \
  --output data/fruit/sentence_v4 \
  2>&1 | tee runs/sentence_v4_data.log
cat data/fruit/sentence_v4/manifest.json
.venv_blackwell/bin/python -c 'import json; from span_editor.v4_data import load; ids=json.load(open("results/span_v2_frozen_dev/next_dev_100_v3_frozen.json"))["ids"]; found={r["id"] for r in load("data/fruit/sentence_v4/dev.jsonl", "dev")}; missing=set(ids)-found; print("frozen IDs present:", len(ids)-len(missing), "/", len(ids)); assert not missing, missing'
```

Check that `train_rows` exceeds the previous 10,109 short-span rows. If it
does not, send the manifest before investing in training. This is a data
coverage check, not a performance claim.
Also confirm that the preflight prints `frozen IDs present: 100 / 100`.

## 2. Cross-fit the selector and train its deployment copy

The first three selector models each predict only rows excluded from their
own training fold. The resulting `oof_predictions.jsonl` is training input
for the generator. The final `full/model` is trained on all training rows
and is used only for development inference. This stage logs every 100 OOF
rows and can resume after a pod interruption by rerunning the same command.
Training checkpoints are written to `/tmp/revproof_selector_v4_state`, outside
the quota-limited course workspace, then removed when each stage completes.
After a fold's OOF predictions are complete, its temporary weights and
checkpoints are removed to save space. The final `full/model` is retained.
Scratch files disappear if the whole pod is replaced; completed OOF fold
prediction files in `runs/` still allow the next run to skip those folds.

If an earlier v4 package failed at `Disk quota exceeded` while saving a
selector checkpoint, first upload and unzip
`revproof_sentence_editor_v4_quota_fix.zip`. A failed step-2000 checkpoint
can fill the quota and prevent even the small code update. Confirm that
`checkpoint-2000` exists, then remove that failed checkpoint only:

```bash
cd ~/revproof
du -sh runs/sentence_selector_v4/fold_0/trainer_state/checkpoint-* 2>/dev/null
test -d runs/sentence_selector_v4/fold_0/trainer_state/checkpoint-2000 && \
  rm -rf -- runs/sentence_selector_v4/fold_0/trainer_state/checkpoint-2000
unzip -o ~/revproof_sentence_editor_v4_quota_fix.zip -d ~/revproof
```

Then run:

```bash
cd ~/revproof
df -h . /tmp
du -sh runs/sentence_selector_v4/fold_0/trainer_state/checkpoint-* 2>/dev/null
.venv_blackwell/bin/python -u -m span_editor.recover_selector_v4 \
  --selector-run runs/sentence_selector_v4 --fold 0
```

The recovery tool moves the newest complete old checkpoint to `/tmp` and
deletes only the old fold's failed and superseded checkpoints. It also
quarantines a `protocol.json` that was truncated by the quota failure, so
the trainer can recreate it from the same command. Its JSON reports the
selected checkpoint. If `restart_from_zero` is true, there was
no complete checkpoint to resume and fold 0 must begin again. Check that
`/tmp` has several GB free before rerunning. Keep the same selector
training arguments so the resumed optimizer and scheduler match.

```bash
cd ~/revproof
set -o pipefail
.venv_blackwell/bin/python -u -m span_editor.train_selector_v4 \
  --train data/fruit/sentence_v4/train.jsonl \
  --dev data/fruit/sentence_v4/dev.jsonl \
  --folds 3 --epochs 2 --max-train-rows 50000 \
  --output runs/sentence_selector_v4 \
  2>&1 | tee runs/sentence_selector_v4.log
test -s runs/sentence_selector_v4/oof_predictions.jsonl
test -s runs/sentence_selector_v4/full/model/config.json
```

## 3. Train the sentence updater

Each training row provides a positive cited-evidence example plus up to two
wrong sentence/evidence examples from the out-of-fold selector. `KEEP` means
the displayed evidence does not justify a correction. The run has a larger
training population and longer target than v2; allow substantial time.

```bash
cd ~/revproof
set -o pipefail
.venv_blackwell/bin/python -u -m span_editor.train_updater_v4 \
  --train data/fruit/sentence_v4/train.jsonl \
  --dev data/fruit/sentence_v4/dev.jsonl \
  --selector-run runs/sentence_selector_v4 \
  --max-train-rows 50000 --max-steps 18000 \
  --save-steps 1000 --logging-steps 100 \
  --output runs/sentence_updater_v4 \
  2>&1 | tee runs/sentence_updater_v4.log
test -s runs/sentence_updater_v4/adapter/adapter_config.json
```

The trainer retains the two latest checkpoints. If interrupted, inspect
`ls -d runs/sentence_updater_v4/checkpoints/checkpoint-*` and rerun the
**identical** command with `--resume
runs/sentence_updater_v4/checkpoints/checkpoint-N` for the latest complete
checkpoint. A falling training loss is not an accuracy result.

### Early, seen-development checkpoint diagnostic

At roughly 2.6 seconds per optimizer step, 18,000 steps take about 13 hours.
To obtain an earlier quality signal, wait until `checkpoint-1000` has saved,
then stop training with Ctrl+C. Confirm that the checkpoint contains
`adapter_config.json`, `adapter_model.safetensors`, and `trainer_state.json`.
Upload and unzip `revproof_sentence_editor_v4_fast_probe.zip`. This code
accepts a Trainer PEFT checkpoint as the adapter and can evaluate 20 IDs
from `results/span_v1_fresh_dev/summary.json`, which were inspected in
earlier experiments. It never uses the untouched future 100 IDs for this
pilot. Run:

```bash
cd ~/revproof
unzip -o ~/revproof_sentence_editor_v4_fast_probe.zip -d ~/revproof
.venv_blackwell/bin/python -m unittest tests.test_span_editor_v4 -q
test -s runs/sentence_updater_v4/checkpoints/checkpoint-1000/adapter_config.json
test -s runs/sentence_updater_v4/checkpoints/checkpoint-1000/adapter_model.safetensors
test -s runs/sentence_updater_v4/checkpoints/checkpoint-1000/trainer_state.json
.venv_blackwell/bin/python -u -m span_editor.evaluate_v4 \
  --data data/fruit/sentence_v4/dev.jsonl \
  --ids-file results/span_v1_fresh_dev/summary.json \
  --selector-run runs/sentence_selector_v4 \
  --adapter runs/sentence_updater_v4/checkpoints/checkpoint-1000 \
  --seen-diagnostic --max-rows 20 --audit-rows 20 \
  --output runs/sentence_v4_seen20_step1000 \
  2>&1 | tee runs/sentence_v4_seen20_step1000.log
cat runs/sentence_v4_seen20_step1000/summary.json
```

This small, previously inspected slice is a format and behavior check. Its
exact count is neither a final v4 result nor a reason to tune on the
frozen 100. If training should continue, run the original updater command
with `--resume runs/sentence_updater_v4/checkpoints/checkpoint-1000` and
the same `--max-steps 18000` and other arguments. Keep the checkpoint
until the diagnostic and resume are complete.

### Short run after an interrupted encoding stage

If the updater exits while `ENCODE UPDATER V4` is still printing, with no
Python traceback or checkpoint, the cause is not established from that log.
The memory-limited revision stores tokenized examples in an indexed JSONL
file under `/tmp/revproof_updater_v4` instead of retaining all token lists
in Python memory. A separate pilot can use the first 4,000 hash-ranked
training rows and their corresponding out-of-fold evidence predictions.
It preserves the full selector, dev partition, and frozen final 100 IDs.
The pilot uses 1,000 optimizer steps, taking roughly 45 minutes at the
observed 2.6 seconds per step. Upload and unzip the latest code package,
then run:

```bash
cd ~/revproof
set -o pipefail
.venv_blackwell/bin/python -u -m span_editor.train_updater_v4 \
  --train data/fruit/sentence_v4/train.jsonl \
  --dev data/fruit/sentence_v4/dev.jsonl \
  --selector-run runs/sentence_selector_v4 \
  --max-train-rows 4000 --max-steps 1000 \
  --save-steps 250 --logging-steps 50 \
  --output runs/sentence_updater_v4_pilot1000 \
  2>&1 | tee runs/sentence_updater_v4_pilot1000.log
test -s runs/sentence_updater_v4_pilot1000/adapter/adapter_config.json

.venv_blackwell/bin/python -u -m span_editor.evaluate_v4 \
  --data data/fruit/sentence_v4/dev.jsonl \
  --ids-file results/span_v1_fresh_dev/summary.json \
  --selector-run runs/sentence_selector_v4 \
  --adapter runs/sentence_updater_v4_pilot1000/adapter \
  --seen-diagnostic --max-rows 20 --audit-rows 20 \
  --output runs/sentence_v4_pilot1000_seen20 \
  2>&1 | tee runs/sentence_v4_pilot1000_seen20.log
cat runs/sentence_v4_pilot1000_seen20/summary.json
```

The pilot output directory is distinct from the original 18,000-step run.
If the pilot crashes, check the training log and pod memory events before
repeating it. Do not present the 20 inspected examples as an unseen result.

### Follow-up after the 1,000-step mixed pilot collapsed to KEEP

The inspected 20-row pilot reported 0/20 changed and 0/20 exact. A direct
audit of its predictions found 93/93 candidate answers were `KEEP`, while
the correct sentence and silver reference evidence appeared in the selector
top pairs for 19/20 rows. The immediate bottleneck is therefore the
generator action behavior, not missing candidate evidence on this slice.
Do not run 18,000 steps with that same mixed objective before diagnosing
the action design.

The next pilot trains only on reference-backed positive edits. The existing
selector supplies ranked sentence/evidence candidates at inference, and the
mechanical evidence checks still gate proposed edits. The positive training
pairs prioritize genuinely out-of-fold selector proposals when they match
the publisher's reference. This tests whether the generator can write a
correction without the `KEEP` collapse. It does **not** establish safe
abstention on no-change inputs, which needs separate validation later.

```bash
cd ~/revproof
set -o pipefail
export HF_HOME="$HOME/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
.venv_blackwell/bin/python -u -m span_editor.train_updater_v4 \
  --train data/fruit/sentence_v4/train.jsonl \
  --dev data/fruit/sentence_v4/dev.jsonl \
  --selector-run runs/sentence_selector_v4 \
  --edit-only --max-negatives 0 \
  --max-train-rows 4000 --max-steps 1000 \
  --save-steps 250 --logging-steps 50 \
  --output runs/sentence_updater_v4_edit1000 \
  2>&1 | tee runs/sentence_updater_v4_edit1000.log
test -s runs/sentence_updater_v4_edit1000/adapter/adapter_config.json

.venv_blackwell/bin/python -u -m span_editor.evaluate_v4 \
  --data data/fruit/sentence_v4/dev.jsonl \
  --ids-file results/span_v1_fresh_dev/summary.json \
  --selector-run runs/sentence_selector_v4 \
  --adapter runs/sentence_updater_v4_edit1000/adapter \
  --seen-diagnostic --oracle-reference --max-rows 20 --audit-rows 20 \
  --output runs/sentence_v4_edit1000_oracle20 \
  2>&1 | tee runs/sentence_v4_edit1000_oracle20.log
cat runs/sentence_v4_edit1000_oracle20/summary.json
```

Oracle reference mode uses the silver edit sentence and cited evidence
to isolate the generator. It is a component ceiling, never an end-to-end
score. If it generates some usable edits, rerun the evaluator without
`--oracle-reference` into a separate `runs/sentence_v4_edit1000_seen20`
directory to measure the actual selector-to-editor path on the same
inspected IDs. Keep the untouched frozen 100 for final assessment.

## 4. Evaluate v2 and v4 on the same frozen 100 IDs

Do this **once after training**. The v2 model is the previously trained
baseline. These IDs were frozen before this v4 work and must not be used for
threshold tuning. The v4 evaluator saves each completed row, so rerunning
the same command resumes an interrupted evaluation.

```bash
cd ~/revproof
set -o pipefail
.venv_blackwell/bin/python -u -m span_editor.evaluate_v2 \
  --data data/fruit/span_v2/span_dev_v2.jsonl \
  --ids-file results/span_v2_frozen_dev/next_dev_100_v3_frozen.json \
  --selector runs/span_selector_v2/model \
  --locator runs/span_locator_v2/model \
  --adapter runs/span_infiller_v2/adapter \
  --output runs/span_v2_next100_v4_pair \
  2>&1 | tee runs/span_v2_next100_v4_pair.log

.venv_blackwell/bin/python -u -m span_editor.evaluate_v4 \
  --data data/fruit/sentence_v4/dev.jsonl \
  --ids-file results/span_v2_frozen_dev/next_dev_100_v3_frozen.json \
  --selector-run runs/sentence_selector_v4 \
  --adapter runs/sentence_updater_v4/adapter \
  --output runs/sentence_v4_next100 \
  2>&1 | tee runs/sentence_v4_next100.log

.venv_blackwell/bin/python -m span_editor.compare_v4 \
  --v2 runs/span_v2_next100_v4_pair/predictions.jsonl \
  --v4 runs/sentence_v4_next100/predictions.jsonl \
  --output runs/sentence_v4_paired
cat runs/sentence_v4_paired/paired_summary.json
```

`v4_unverified` measures the sentence generator before mechanical checks;
`v4_verified` is the proposed deployed condition. The paired summary
reports exact match, coverage, v2-only/v4-only exact cases, and novel-number
subgroups. The preset milestone is **at least 40/100 silver full exact on
these new IDs**, plus improved blinded factual support; it is a research
target, not a promised result. Do not optimize the gate on these 100 IDs.

Fill `runs/sentence_v4_paired/audit_blind.csv` using the supplied evidence
before opening `audit_key_keep_separate.json`. A nonexact sentence can still
be useful; an exact silver sentence can still lack support.

## 5. Send back the compact results

```bash
cd ~/revproof
tar -czf ~/revproof_sentence_v4_results.tgz \
  data/fruit/sentence_v4/manifest.json \
  runs/sentence_selector_v4/protocol.json \
  runs/sentence_updater_v4/protocol.json \
  runs/sentence_updater_v4/train_metrics.json \
  runs/span_v2_next100_v4_pair/summary.json \
  runs/span_v2_next100_v4_pair/predictions.jsonl \
  runs/sentence_v4_next100/summary.json \
  runs/sentence_v4_next100/predictions.jsonl \
  runs/sentence_v4_paired/paired_summary.json \
  runs/sentence_v4_paired/audit_blind.csv
ls -lh ~/revproof_sentence_v4_results.tgz
```

Keep weights and the audit key on DataHub. Send the archive and, after
scoring, the completed blind audit separately.
