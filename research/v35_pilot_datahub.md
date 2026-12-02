# V35 pilot on DataHub

This package implements only the two inexpensive gates before another long training run. It does not contain model weights, input data, or an untested training adapter.

## 1. Upload and extract

Upload `revproof_v35_fact_plan_and_30b_pilot.zip` into `/home/xil277` in JupyterLab, then run:

```bash
cd ~/revproof
unzip -o ~/revproof_v35_fact_plan_and_30b_pilot.zip -d ~/revproof
```

## 2. CPU fact-plan feasibility audit

```bash
cd ~/revproof
bash tools/run_v35_fact_audit_datahub.sh
cat runs/v35_fact_audit/summary.json
```

This scans all available V2 and V10 training edits, deduplicating by article, and the fixed frozen development 300. It checks cited-reference presence, whether a new value appears in one cited item or a labelled table cell, and whether old text can be removed by a sentence replacement. The 50-row train-only sample is `runs/v35_fact_audit/manual_fact_plan_audit50.jsonl`; inspect it for incorrect table columns, time, subject, and relation before training. The audit deliberately **does not** claim semantic relation extraction, support, or an achievable accuracy ceiling. It also reports whether the current corpus contains only replacement operations, so DELETE/INSERT labels are not invented.

## 3. Qwen3-30B 4-bit pilot

Check available GPU memory first:

```bash
nvidia-smi
```

Run two examples to verify model loading, prompt format, and memory before spending time on all 30:

```bash
cd ~/revproof
V35_LIMIT=2 bash tools/run_v35_model_ceiling_datahub.sh
cat runs/v35_qwen30b_hard30/summary.json
```

If the two rows finish without CUDA OOM, continue the same saved run:

```bash
cd ~/revproof
V35_LIMIT=30 bash tools/run_v35_model_ceiling_datahub.sh
cat runs/v35_qwen30b_hard30/summary.json
```

The code reuses the saved V26 selected location and gold-location diagnostic on frozen rows 101–130. It uses the same old sentence, evidence item, prompt, 512-token input limit, 64-token output limit, and deterministic decoding. It compares **trained 14B** with **zero-shot 30B**; any observed difference mixes model capacity and training status. Both raw 30B outputs and a deployable fallback to the 14B output on invalid generation are saved. Results resume from `completed_rows` after a terminal disconnect. If loading fails with CUDA OOM, stop and report the traceback and free memory instead of retrying the same setup.

Review `manual_review.csv` for complete semantic update, evidence support, and unsupported extra facts. Silver exactness and the posthoc union are separate diagnostics. The pilot cannot establish generalization; rows 101–130 have already been inspected for V34.

## 4. Export for review

```bash
cd ~/revproof
tar -czf ~/revproof_v35_pilot_review.tgz \
  runs/v35_fact_audit/summary.json \
  runs/v35_fact_audit/manual_fact_plan_audit50.jsonl \
  runs/v35_qwen30b_hard30/protocol.json \
  runs/v35_qwen30b_hard30/summary.json \
  runs/v35_qwen30b_hard30/predictions.jsonl \
  runs/v35_qwen30b_hard30/manual_review.csv
```

Download that archive and attach it for paired analysis. Training the operation editor is contingent on a reviewed signal from the CPU audit and 30B pilot; the next training data must be assembled without fitting anything to the frozen 300 or reserved 682.
