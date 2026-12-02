# V19 paired 100-article row audit

Source: user-uploaded `revproof_v19_seen100_review.tgz`; compared by article ID
with the saved V17 V2-first predictions on the same inspected silver slice.

- V17 and V19 have **exactly the same 23 final-exact IDs**. No row-level gain
  or loss is hidden by the tied aggregate count.
- V19 gold-location oracle rises from 38 to 40. The two new IDs are 35784650
  and 24052349; neither becomes final-exact. No prior oracle-exact row is lost.
- Of V19's 40 oracle-exact rows, 17 are final-inexact. Among those 17, an
  exactly reconstructable span with a silver-cited reference occurs in only
  2 top-1, 4 top-4, and 9 top-8 interleaved V2/V16 proposal pools. This is
  retrospective silver reachability, not generated accuracy.
- The interleaved pool has cited/reconstructable coverage of 53/100 at top-4
  and 66/100 at top-8. V2's own list covers 56/100 at top-4 and 61/100 at
  top-8. Interleaving V16 proposals therefore slightly dilutes the first four
  slots while broadening the first eight. A deployable order or scorer must
  be assessed on generated output, not chosen using these development labels.
- V19 selected a V2-origin edit in 91 articles, V16 in eight, and no edit in
  one. Of the eight V16-origin selections, one is exact. Its first-valid
  decoding evaluated 111 of 400 candidate slots. The large gap between
  oracle and final behavior is therefore still chiefly a location/evidence
  and proposal-order problem.

Decision: do not scale V19 boundary augmentation based on this run. The
controlled Qwen3-14B and Mistral NeMo 12B model swaps can test whether
generator capacity/family raises the oracle condition. The top-8 output
oracle should be measured before spending GPU time on a proposal scorer.
The inspected development labels cannot serve as inference features.

## Completed exhaustive top-8 pilot on the first 20

The user ran all 158 available V2/V16 candidate prompts for these 20
articles. The model produced 143 syntactically valid replies, but at least
one full-exact output exists for only 5/20 articles. First-valid is 4/20;
selection by mean generation log-probability is 2/20. A retrospective
silver-cited/reconstructable span exists in the top-8 pool for 14/20. Thus
valid JSON and mechanically feasible locations are not translating into
correct replacement text. A reranker over these saved outputs could add at
most one exact article over first-valid, so reranker training is not the next
GPU investment. Prioritize generation on varied candidate/evidence contexts
and effective distinct training edits, while measuring location separately.
