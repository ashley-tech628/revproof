# V28 multi-location generation pilot

V27 showed that Qwen, zero-shot T5Gemma and literal copy at the *same*
predicted location added no exact revisions on the first 30 frozen articles.
V28 reuses the saved Qwen3-14B prediction and the same V26 locator/generator
checkpoints. It builds a V2-only top-eight proposal pool, chooses up to
three additional distinct locations (one alternate sentence, one alternate
span in the original sentence, then the next ranked location),
and generates one Qwen edit per location. A saved V26 checkpoint/protocol
hash check prevents a silent change of model. Each article is saved as it
finishes, so rerunning the command resumes.

This V2-only pool differs from the original V26 V2/V16 interleaved pool;
the comparison is paired on article IDs and the saved Qwen baseline, not
an exact replay of V26's proposal pool. This avoids retraining a V16 span
locator that may have been lost from `/tmp`.

Run on DataHub:

```bash
cd ~/revproof
unzip -o ~/revproof_v28_multiloc_datahub.zip -d ~/revproof
bash tools/run_v28_multiloc_datahub.sh 30
```

Set `V28_ADAPTER` if the backed-up Qwen adapter has another path.
The script checks its hash and both persistent locator hashes against the
saved V26 protocol. Outputs are
`runs/v28_multiloc_validation100/{summary.json,predictions.jsonl}`.

`union_exact` is a posthoc candidate oracle, not deployed accuracy. Only if
it improves over `qwen_exact` should the experiment extend to 100 rows and
then train a ranker on *real train-only model candidates*. The 682 reserved
articles are excluded. This test does not evaluate a fine-tuned T5Gemma;
that remains a separate generator branch.
