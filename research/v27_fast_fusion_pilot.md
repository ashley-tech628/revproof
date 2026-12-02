# V27 fast output-fusion pilot

## Objective and limits

Reuse the saved frozen-300 Qwen3-14B output. At each Qwen-predicted location,
T5Gemma-L-L-UL2-IT generates at most two replacement phrases, and an
independent literal-evidence extractor proposes at most two. Each phrase is
spliced into the old article. A DeBERTa-v3-small cross-encoder scores the
old sentence, evidence, and complete proposed sentence jointly. The ranker
is trained with a group softmax on FRUIT *train* articles only, with one silver
positive and up to three synthetic hard negatives per group.

This is a low-cost complementarity test. T5Gemma is instruction-tuned but **not
FRUIT-fine-tuned** here. All three branches share Qwen's predicted location,
so they cannot recover a missing target sentence or span. The copy branch
only reaches values literally present in the selected evidence item. The
train-only ranker may not generalize from synthetic negatives to real model
errors. Candidate-union exact is a posthoc oracle diagnostic. The 682
reserved articles are excluded from inference, training, and scoring.

## DataHub run

Upload the ZIP into `$HOME`, then run:

```bash
cd ~/revproof
unzip -o ~/revproof_v27_fusion_datahub.zip -d ~/revproof
bash tools/run_v27_fusion_datahub.sh 30
```

The script trains the ranker once under `/tmp`, then evaluates 30 of the
frozen 300 development articles, printing each row. Reuse the same process
and result directory to extend to 100 rows:

```bash
bash tools/run_v27_fusion_datahub.sh 100
```

If DataHub restarts and clears `/tmp`, retraining is necessary. To preserve
the ranker before a restart, copy its directory to `runs/` if quota permits.
The results are in `runs/v27_fusion_validation100/summary.json` and
`predictions.jsonl`. Model access may require accepting Google's Gemma
license and `hf auth login`. For a copy-plus-Qwen diagnostic, set
`V27_SKIP_T5=1 V27_OUT=runs/v27_copy_only_validation100` before the first run.

## Decision

First compare `candidate_union_exact` with `qwen_exact` on 30/100 rows. If
the union gains little, this zero-shot, location-fixed configuration lacks
complementary answers;
do not spend time on a larger ranker. If the union improves but
`selected_exact` does not, audit the ranker and train with real, train-only
model proposals. Any gains here require a paired review of factual support
and edit completeness; silver exact match alone is insufficient.
