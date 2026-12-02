# V41: Train Qwen3-14B to repair real Qwen drafts

## Why this objective

V40's zero-shot prose branch added zero exact candidates in its first 30 training articles. V39's guarded selector switched three of 40 frozen articles and added zero exact matches. V33/V36 continuation on gold sentences or narrow transfer examples also gave no paired gain. In the V26 frozen 300, 133 rows have a correctly located sentence and cited evidence but a nonexact replacement. V41 focuses on this error class without changing the locator or adding another generator branch.

The generator is the existing Qwen3-14B V21 adapter. It creates a **real draft** on training articles disjoint from the 5,000 articles used by V21. The training target is either `KEEP` or a JSON instruction replacing one unique quote in the draft. The program copies all other characters and article sentences. New numbers require support in the evidence or the draft. Invalid output falls back to the saved baseline.

## Data and leakage controls

- Collect 5,500 hash ordered, positively cited V2 training rows outside all V21 training article IDs (5,967 rows are available in the current DataHub data). Gold training location and citation are used to make these drafts; silver target is read only afterward. This is a **train-only oracle-location condition**, so a distribution gap remains at predicted locations.
- Split usable rows by article ID into 90% train and 10% held. `KEEP` and `REPLACE` use the same raw old sentence, draft and evidence input format. Nonexact replacements require the cited evidence to contain newly introduced content tokens; table cases additionally pass the V36 relation gate. These checks are data filters, not entailment.
- `manual_audit80.jsonl` is emitted during preparation for human support and stale-fact review. Inspect it before committing to a long run. With additional collected drafts, use a new training output path/protocol.
- DataHub runtime outputs are placed in `runs/`. A per-row JSON file permits collection and evaluation to resume after a session restart. Trainer checkpoints are saved every 100 steps.
- Frozen 101–130 and frozen 300 are paired against exact saved V26 baselines. The previously much-inspected first 100 are diagnostic only. The reserved 682 are excluded from this patch.

## Run order on DataHub

```bash
cd ~/revproof
unzip -o ~/revproof_v41_repair_datahub.zip -d ~/revproof
bash tools/run_v41_repair_datahub.sh check 3000
bash tools/run_v41_repair_datahub.sh collect 3000
bash tools/run_v41_repair_datahub.sh prepare
# Review runs/v41_local_repair14/manual_audit80.jsonl
bash tools/run_v41_repair_datahub.sh train
bash tools/run_v41_repair_datahub.sh held 100
bash tools/run_v41_repair_datahub.sh frozen30
cat runs/v41_repair_held/summary.json
cat runs/v41_repair_frozen101_130/summary.json
```

If held and frozen30 show actual paired gains without unsupported changes, run `frozen300`. The 800-step train is configurable with `V41_STEPS=...` **before** preparation; a changed step budget requires a fresh output directory/protocol. Re-running the same command after reboot resumes collection and training. Stop only after reviewing gains, losses, unsupported facts and edit F1, not training loss alone.

This experiment may fail: an oracle-location train draft and a predicted-location development draft are different distributions, and silver exact match is not factual support. The result will tell us whether a trained revision operation creates genuinely complementary full edits before any comparator or larger model is trained.
