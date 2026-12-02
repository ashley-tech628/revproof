# Colab V15 open-span pilot

V13/V14 were limited by V2's proposed span locations. V15 shows Qwen3-14B the old numbered sentences, up to four V2 span hints and up to five associated evidence items. It may return a different verbatim old substring and a short replacement. The renderer copies everything outside that substring. New numbers must occur in the shown cited evidence or the old sentence. No gold location, replacement or citation is shown at inference.

This is an exploratory test on the already inspected first 20 FRUIT development rows. The code does not claim a performance gain. Review the generated edits and evidence before expanding to 100 rows.

## 1. On DataHub, make the small input archive

```bash
cd ~/revproof
test -s data/fruit/span_v2/span_dev_v2.jsonl
test -s runs/span_v2_next100/predictions.jsonl
tar -czf ~/revproof_v15_inputs.tgz \
  data/fruit/span_v2/span_dev_v2.jsonl \
  runs/span_v2_next100/predictions.jsonl
ls -lh ~/revproof_v15_inputs.tgz
```

Download `~/revproof_v15_inputs.tgz` from DataHub.

## 2. On Colab

Select a GPU runtime. Open `revproof_v15_colab.ipynb`, run its cells, and upload both `revproof_v15_colab_code.zip` and `revproof_v15_inputs.tgz` when prompted. The notebook checks CUDA, installs only the required model packages, runs tests and evaluates the first 20 rows. It creates and downloads `revproof_v15_seen20_review.tgz` containing the summary, predictions and manual review CSV. It contains no model weights.

The model is 4-bit Qwen3-14B. A GPU with roughly 16 GiB may be tight; the notebook prints available memory before loading. If model loading fails from out-of-memory, send the traceback and GPU name rather than changing the model silently, because a different model would not be a paired architecture comparison.

Compare `open_or_v2` with the same-row V2 and previous Qwen14 results. A complete semantic update and factual support require row-level review. Only after this inspected pilot should the approach be frozen and tested on new rows.
