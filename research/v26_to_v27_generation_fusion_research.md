# V26 → V27: generation and fusion research decision

## What the frozen validation actually says

The V26 Qwen3-14B system produced 71/300 full exact revisions. With the
silver location and one cited evidence item supplied, the same generator
produced 113/300. The top-eight candidate pool contained an exactly
reconstructable cited edit for 200/300 articles, but the first-valid rule
selected a V2-origin candidate 276 times and a V16-origin candidate 23 times.
Of 229 nonexact outputs, 66 selected the wrong silver sentence, 119 a
different span in the right sentence, 8 a noncited evidence item, 35 had
the silver span/citation but a different realization, and 1 selected none.
These are silver-boundary diagnostics, not human correctness labels.

The V21 training run selected 2,000 V2 and 3,000 V10 distinct edits, then
filtered unusable examples and trained for one pass; the available V10
source contains about 36,500 edits. Thus the
strongest generator has not been tested with a large, curated training set.
Earlier FLAN-T5 and Qwen runs with different objectives do not answer that
specific question. The present data do rule out a simple model-size-only
explanation: Qwen3-14B improves gold-location generation more than it
improves the full pipeline. Increasing its size cannot recover a target
sentence or span that the proposal stage omitted.

## Literature and fit to this problem

- FRUIT introduces evidence-conditioned article updating, over 170,000
  distantly supervised pairs, a 914-instance supported gold set, and EdiT5,
  which uses copy/reference tokens to concentrate generation on edits:
  <https://aclanthology.org/2022.naacl-main.269/>. This motivates compact
  edit output and separate evidence selection. FRUIT silver references
  cannot by themselves validate factual support.
- FELIX decomposes text editing into token retention/reordering and insertion;
  LaserTagger uses edit tags. Their exact-copy behavior suits local revision,
  but neither directly solves selecting a current fact from FRUIT evidence:
  <https://aclanthology.org/2020.findings-emnlp.111/>,
  <https://aclanthology.org/D19-1510/>.
- T5Gemma offers an instruction-tuned 2B-encoder/2B-decoder checkpoint,
  `google/t5gemma-2b-2b-ul2-it`, suitable for an independent short-span
  generator family. It needs task fine-tuning and Hugging Face license access:
  <https://huggingface.co/google/t5gemma-2b-2b-ul2-it>.
- Evidence-based factual error correction demonstrates evidence-conditioned
  masked correction with T5; its metrics are on a different task and cannot
  be transferred to FRUIT: <https://aclanthology.org/2021.acl-long.256/>.
- ListT5 shows how a listwise encoder-decoder can compare multiple passages
  jointly; this is a method for candidate selection, not a proven FRUIT gain:
  <https://aclanthology.org/2024.acl-long.125/>.
- A 2026 FRUIT study finds that evidence order and structure affect results,
  and flags leakage/benchmark limitations:
  <https://aclanthology.org/2026.gem-main.28/>.
- FineEdit is a released model specialized for instruction-based local edits.
  Its benchmark includes Wikipedia but does not establish performance on
  evidence-conditioned FRUIT revisions, so it is an optional zero-shot
  comparison rather than the principal training path:
  <https://aclanthology.org/2025.findings-emnlp.118/>.

## Prioritized experimental branches

### A. Expanded Qwen3-14B span generator (highest priority)

Keep V21's prompt and deterministic splice, so data scale is the controlled
change. Use distinct article-disjoint training edits from V2 plus V10,
initially about 20,000 usable short edits, then the full eligible set if the
training holdout improves. Include gold windows and inference-like proposed
windows; balance table/text evidence, numerics, short/long replacements,
and target-absent-from-evidence cases. Avoid the KEEP-heavy objective that
suppressed edits in V18. Compare one and two passes by a separate training
holdout, recording model/checkpoint/data hashes. A larger LoRA rank may be
tested only after the data-scale ablation.

### B. Independent encoder-decoder infiller

Fine-tune T5Gemma 2B-2B UL2-IT to output only the replacement span from
`old sentence + marked span + selected evidence`. Use the same curated
train IDs as branch A, and the same deterministic splice. A short output
removes the full-sentence copying burden that weakened V10's FLAN-T5 setup.
If the checkpoint does not fit the 24 GB DataHub slice with quantized LoRA,
use the smaller T5Gemma instruction-tuned checkpoint. Measure gold-input
generation first; proceed to system integration only if it adds correct
revisions beyond Qwen on the 300 frozen rows.

### C. Evidence-copy route for literal facts

Train an evidence value extractor for numbers, dates, names, and table cells,
plus a span selector. Apply a copied value through a deterministic renderer.
Route to this branch only when the extracted value is compatible with the
old sentence and evidence relation; otherwise use A/B. Only 109/300 silver
new spans appear verbatim in cited evidence, so a pure copier cannot be
the sole editor. Exact text absence does not prove that the evidence is
semantically insufficient.

### D. Output-level fusion rather than first-valid selection

Generate a small set of revisions from the top-ranked candidates with A,
B, and C. Train a listwise reranker on *complete proposed edits*, using
old article, marked span, evidence, and proposed revision jointly. Include
hard negatives seen in V26 (wrong sentence, wrong span, wrong time/team,
duplicated phrase, missing qualifier). This differs from the V22/V23
pointwise ranker, which had few positive candidate pools and ranked
locations without seeing the realized revision. Score factual support,
targeted change, and preservation of unrelated text. Calibrate any abstain
threshold on training holdout, then freeze it before evaluating V26.

## Evaluation and stopping rules

1. Report gold-location generation and actual system output separately.
   For A/B, the oracle comparison tests realization; for D, use the same
   candidate pool and generation budget as the V26 baseline.
2. Report candidate top-1 and top-8 silver reachability, full exact,
   edit-content F1, numeric cases, paired gains/losses, and human-judged
   primary fact, completeness, support, and unrelated changes.
3. Use the 300 frozen development rows for model selection. Keep the 682
   reserved rows untouched until the design is fixed. Do not train on any
   development target or use the gold citation in deployable inference.
4. A 50% full-exact target means at least 150/300. V26's gold-input 113/300
   shows that candidate ranking alone is not a credible route to that mark;
   realization must improve as well. No published result cited here
   guarantees a particular gain on this project.

## Recommended sequence

Run A first because it is the cleanest missing ablation and reuses the best
working model. In parallel, prepare B as an architecture-diverse generator.
Use C for evidence-literal cases, then evaluate D on the union of actual
outputs. Avoid a larger untuned decoder-only model or an unconstrained
full-article generator as the next principal experiment.
