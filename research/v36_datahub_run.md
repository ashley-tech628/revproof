# V36 DataHub short sentence replacement pilot

Upload `revproof_v36_sentence_datahub.zip` to DataHub's home directory. In a fresh terminal:

```bash
cd ~/revproof
unzip -o ~/revproof_v36_sentence_datahub.zip -d ~/revproof
V36_STAGE=prepare bash tools/run_v36_sentence_datahub.sh
```

Preparation uses the CPU/tokenizer, audits article-disjoint train/dev IDs, selects 2,000–3,000 cited replacements, and writes `runs/v36_sentence14_pilot150/manual_train_audit50.jsonl`. Examine the 50 records for wrong relation, wrong entity, wrong time, or unremoved old relation. The lexical filter is a screen only. If preparation reports fewer than 2,000 rows, share the printed filter counts; do not silently loosen the criteria after looking at development outcomes.

Run the short training and watch each 10-step log:

```bash
V36_STAGE=train bash tools/run_v36_sentence_datahub.sh
```

This starts from the exact saved V21 Qwen3-14B adapter. It performs 150 optimizer steps with effective batch 4: at most 600 example presentations sampled from the 2,000–3,000-row pool. This is an early signal, not a full pass over the pool. Persistent checkpoints are saved at 50, 100 and 150, and the final adapter is under `runs/v36_sentence14_pilot150/adapter`. If the DataHub process ends, rerun the same command; `--resume-auto` chooses the latest complete checkpoint. `HF_HOME` may use `/tmp`, but `runs/` should be on persistent storage. A restart before the first 50-step checkpoint loses that initial work.

First check two frozen rows, then resume the remaining 28:

```bash
V36_STAGE=eval V36_LIMIT=2 bash tools/run_v36_sentence_datahub.sh
V36_STAGE=eval V36_LIMIT=30 bash tools/run_v36_sentence_datahub.sh
cat runs/v36_sentence14_hard30/summary.json
tar -czf ~/revproof_v36_hard30_review.tgz \
  runs/v36_sentence14_pilot150/protocol.json \
  runs/v36_sentence14_pilot150/manual_train_audit50.jsonl \
  runs/v36_sentence14_hard30/protocol.json \
  runs/v36_sentence14_hard30/summary.json \
  runs/v36_sentence14_hard30/predictions.jsonl \
  runs/v36_sentence14_hard30/manual_review.csv
```

Download the `.tgz` from JupyterLab. The evaluator resumes by completed row, so a re-login does not require starting all 30 outputs again. The reference is the **unchanged** saved V26 Qwen3-14B span editor at identical locations and evidence IDs. The V36 branch generates a whole sentence, while the assembler copies the rest of the article. The oracle location is diagnostic only. Review the paired gains and losses for support and obsolete clauses; the silver union is a posthoc upper bound.

If V36 adds no supported candidate beyond baseline or loses as many supported edits as it gains, stop the 150-step configuration and diagnose training coverage before spending more GPU time. If it adds candidates, next run a raw-evidence-only ablation and test a real-output candidate selector on a different frozen cohort. Keep the reserved 682 articles untouched until procedures are fixed.
