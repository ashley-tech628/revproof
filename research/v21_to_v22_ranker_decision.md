# V21 review and V22 controlled experiment

## What the completed runs establish

The 100 FRUIT short-edit articles below are the **same repeatedly inspected
silver development IDs**. Counts are paired diagnostics, not independent test
accuracy or verified factual support.

| System | Actual full exact / 100 | Gold-location generation / 100 | Edit-content F1 |
| --- | ---: | ---: | ---: |
| V2 forced edit | 20 | — | 0.4966 |
| V17, Qwen3-8B, gold-window training | 23 | 38 | 0.4682 |
| V19, Qwen3-8B, boundary variants | 23 | 40 | 0.4812 |
| V20, Qwen3-14B, gold-window training | 21 | 42 | 0.4679 |
| V21, Qwen3-14B, V16-proposed train windows | **27** | **47** | **0.4902** |

V21 versus V20 gains seven exact articles and loses one. Two gained articles
are chiefly orthographic changes; one was already exact under V2. The other
four include a place, a club, or a required qualifier. The loss changes
"Delta One" into "Delta One and". Inspecting evidence is still necessary:
the silver-cited reference IDs do not guarantee factual support, and one
orthographic exact V21 output selected an unrelated evidence item. Another
exact output selected a non-cited item that nevertheless states the target
team, illustrating why cited-ID equality is not a full support metric.
The gained IDs are 49625783, 57877408, 55849415, 34609412, 11412804,
47247413, and 5310971; the lost ID is 693797. Across the two models, 56/100
final article strings are identical, so the net gain conceals many changed
non-exact outputs. The input V21 predictions file has SHA-256
`15d64619816a27bbe8db8dc8535ef0f8398bef723f786defefee852feeba8526fe`.

The broader V1–V21 pattern is consistent. V1/V2 establish the value of a
localized edit and deterministic copying. Full-sentence/plan variants V4–V10
failed primarily through KEEP collapse, invalid plans, and wrong or missing
facts. V12 trained on larger short-window data but remained below V2 at
14/100. Zero-shot Qwen did not beat the trained edit model. V17/V19/V20/V21
show improving gold-input generation, with actual output lagging because the
first valid candidate is often at the wrong sentence, span, or evidence item.
V18's abundant null targets suppressed edits; therefore V22 leaves the V21
generator untouched and trains candidate ranking separately.

For V21, a **silver-cited exactly reconstructable** candidate occurs at rank
one in 38/100 and somewhere in the first four in 53/100. Among the 73 V21
non-exact outputs, 45 lack such a candidate in the first four; 28 have one
but still fail. The V21 first-valid policy selects V2-origin proposals for
94/100 articles. These figures are retrospective reachability checks; an edit
may be semantically sound without reproducing the silver sentence.

## V22 question and protocol

**Question:** Can a separately trained candidate scorer improve the V21
generator at the *same* four-candidate and generation budget?

1. Choose 5,000 distinct V10 training articles excluding all V2 training
   article IDs and the V16/V21 training selection. Recreate the inference
   V2/V16 candidate pool with the saved V2 selector, V2 locator, and V16
   locator. Never pass the silver edit into these proposal models.
2. Label a proposed candidate positive only when its sentence, span, and
   cited evidence can exactly reconstruct that training row's silver revised
   sentence with a replacement of at most 80 characters. Use the earliest
   hard negatives but balance them per article. Do not mark a non-cited
   reconstructable candidate false, because other evidence may support the
   same edit; omit other sentences of multi-edit articles from negative labels.
   This is a noisy silver objective, not a truth label.
3. Split ranker training and validation by article ID. Train a RoBERTa
   cross-encoder on the old sentence with marked span and the one evidence
   item. Inspect held-training-article rank-1 reachability against the
   original order before touching development outputs.
4. Freeze the ranker. On the same 20 and then 100 development IDs, rank the
   same top-four pool, run the unchanged V21 Qwen3-14B adapter in that order,
   and compare directly with saved V21 first-valid predictions. Report paired
   gains/losses, exact, F1, and examples. A later top-eight experiment is a
   separate candidate-budget ablation.

This isolates proposal ordering. It does not increase model size, change the
generator prompt, or train on development answers. The proposal generator is
resumable because collecting thousands of V2/V16 training pools is the most
expensive preprocessing step. The scorer is small compared with Qwen3-14B.

After the DataHub pod reset, the original V16 locator and V21 adapter under
`/tmp` were lost. The recovery runner can retrain V16 for **training-pool
collection** and train the V22 ranker without V21. The saved development
V16 candidate list remains frozen, so the new training locator is not the
identical checkpoint that produced those development candidates. Record this
as a proposal-distribution limitation in the eventual comparison. Do not
reconstruct V21 weights from its prediction JSONL; this is impossible.

## Decision rule

Continue to the paired 100 only if the held-training-article ranking is
better than the original rank one and the 20-row run has no systemic
regression in exactness or edited content. If it merely reorders errors,
prioritize raising locator coverage and adding more **distinct** positive
training edits to the generator; do not repeat V18's KEEP-heavy objective.
Any paper claim needs an untouched article-disjoint set and blinded review
of primary-fact correctness, completeness, unsupported additions, and
evidence support. [FRUIT](https://aclanthology.org/2022.naacl-main.269/)
distinguishes distantly supervised silver data from its supported gold set.

The architecture follows the edit-and-infill decomposition of
[FELIX](https://aclanthology.org/2020.findings-emnlp.111/). Training on
inference-like proposals addresses the distribution mismatch studied by
[Agrawal and Carpuat](https://aclanthology.org/2022.acl-long.520/).
The separate proposal scorer is analogous to
[Sorokin's edit reranking](https://aclanthology.org/2022.emnlp-main.785/),
though that paper studies grammatical error correction, not evidence-grounded
factual revision. The V22 benefit here is therefore an experiment, not a
result borrowed from that domain.
