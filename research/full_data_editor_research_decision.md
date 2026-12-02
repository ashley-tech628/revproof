# Research decision after the V1–V9 FRUIT pilots

## Target and evidence

The stretch target is at least 60/100 silver full-article exact matches on a
newly frozen, single-edit short-span development set. This is distinct from
factual support and from the published FRUIT UpdateROUGE scores. The existing
100-row V2 development slice and first 20 V9 rows have been inspected.

The paired V2 result is 20/100 forced full exact (V1: 9/100). On these 100
rows, 7 lack the gold sentence among selected pairs, 41 more lack the exact
gold span among eight candidates, 27 more have the gold span but no correct
replacement, and 5 have a correct candidate that the final ranker misses.
The gold-location and gold-reference infiller diagnostic reaches 44/100. Thus
neither the current candidate set nor the current generator can yield 60/100
through threshold tuning alone.

V3's hard-negative boundary ranker was trained for two epochs and reduced
top-eight exact-span recall from 65/100 to 57/100. V7b's tagger ran for 1.61
epochs but had only 5/20 exact masks and 0/2 numeric examples covered with a
reference. V6's generated plans were invalid on 20/20. V8's 1000-step run
processed 0.19 epoch and scored 3/20 vs the archived V4's 4/20. V9 processed
0.20 epoch and scored 1/20 vs paired V2's 5/20; repairing a common slot-marker
syntax error produced zero additional gold replacement phrases. The V9
preflight selected 12,000 rows but produced only 5,098 distinct positive
edits, including 1,884 copy positives and 104 numeric positives. Repetition
does not add distinct supervision.

The full FRUIT paper has 114K training articles and 407K edits, including
135K substitution edits. Our V2 converter retained 10,109 short-span train
rows. V8 read from 102,865 available training articles, sampled 50,000 and
encoded 19,902 after filtering; only 1,977 encoded rows contained multiple
edits. Its pilot processed less than one fifth of an epoch. The bottleneck is
therefore effective supervised coverage plus train/inference mismatch, not
merely a lack of raw publisher data. More steps may help V8/V9 learn their
formats, but the V3 counterexample shows that steps alone do not fix the
objective or candidate distribution.

## Literature implications

- FRUIT's EDIT5 uses copy tokens for untouched sentences and reference tokens
  before edited text. On the 914 human-corrected gold cases, EDIT5-Base gets
  39.7 and EDIT5-3B gets 41.1 UpdateROUGE-L; these are not exact-match rates.
  In a 100-output manual analysis, the authors counted 50 grounded updates.
  The reported 50.2 UpdateROUGE-L with oracle control codes uses gold-derived
  instructions and is not an inference result.
  [FRUIT](https://aclanthology.org/2022.naacl-main.269.pdf)
- EdiT5 and FELIX separate content preservation from insertion. This supports
  exact copying of untouched source sentences, but our V6–V8 results show
  that forcing a brittle JSON or token-mask representation can lose content.
  [EdiT5](https://aclanthology.org/2022.findings-emnlp.156/),
  [FELIX](https://aclanthology.org/2020.findings-emnlp.111/)
- A ToTTo input audit finds that wrong or unclear row/column mappings cause
  factual errors; correcting inputs reduced errors in its controlled study.
  This motivates structurally explicit table cells, not a numerical claim
  about gains on FRUIT.
  [ToTTo input study](https://aclanthology.org/2024.naacl-long.408/)
- VitaminC trains fact verification on near-identical evidence pairs with
  different factual implications. This motivates FRUIT hard negatives that
  swap table columns, years, entities and old/new facts.
  [VitaminC](https://aclanthology.org/2021.naacl-main.52/)
- A 2026 FRUIT replication reports that more evidence and larger edits make
  generation harder, and that simple reflection/evidence reordering did not
  consistently improve scores. Its scores also use UpdateROUGE, not exact.
  [GEM study](https://aclanthology.org/2026.gem-main.28.pdf)

## One coherent next experiment

1. **Data audit first.** From all 102,865 available training articles, derive
   sentence-level EDIT5 operations, including multiple edited sentences and
   insertion cases. For each, record whether its target claim is supported by
   cited evidence, whether a new number is recoverable, token lengths and
   table/prose type. Manually audit a stratified train sample. Keep distinct
   counts for usable supervision; do not call all 407K edits evidence-backed.
2. **Train on deployment-shaped inputs.** Generate out-of-fold training
   predictions for sentence/evidence selection and broad edit windows. Use
   these noisy predictions as editor inputs, with true updated sentences as
   targets when alignment is valid. The editor should output a replacement
   sentence or clause, while unchanged sentences are copied by code. This
   avoids V2's exact character-span bottleneck and V6/V9's fragile syntax.
3. **Make evidence selection relation-aware.** Represent tables as subject,
   row key, column, value and date. Train a lightweight ranking/verifying
   model with same-row wrong-column, same-column wrong-row, and conflicting
   time negatives. For numbers, copy the selected value programmatically
   after selecting the relation; generate only the surrounding grammar.
4. **Compare to an official-format baseline.** Implement the paper's EDIT5
   source-copy and reference-token objective on the same usable population.
   Start with T5-Base or Large so one to two passes over distinct examples
   are affordable; compare with the existing FLAN-T5-XL LoRA under explicit
   equal-data and equal-compute settings. The paper's small model-size gap on
   UpdateROUGE is a reason to test this, not a predicted exact-match gain.
5. **Use a candidate oracle gate.** On held-out training IDs, record correct
   sentence/evidence coverage, whether any generated candidate is exact,
   selection exact, numeric exact and human-judged support. Do not spend on
   a long reranker or verifier unless candidate-oracle exact reaches at least
   75/100, leaving room for selection errors while targeting 60/100.
   Then evaluate once on a newly frozen article-disjoint development slice.

This plan could deliver a large gain because it addresses the measured
location and phrase failures simultaneously. No published result establishes
60% exact on our subset, and current results do not imply it is guaranteed.
