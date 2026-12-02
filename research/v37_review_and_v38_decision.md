# V37 frozen rows 131–230: review and V38 decision

Input: user-supplied `v37_evidence_plan_131_230_review.tgz`. The archive
contains 100 paired predictions, one protocol, a summary, and a header-only
manual review CSV. Local data, split, inspected-baseline, and V37 code hashes
match the archived protocol; the 300-row Qwen baseline file itself was not
available locally for an independent file-hash check. The protocol records its
hash as `6fa4e8932d851469f0faac2c3a38a50a1c76f40d4b8589c5695c974b2f6debd9`.

## Result

| Metric | Saved Qwen baseline | V37 selected |
| --- | ---: | ---: |
| Silver full exact | 19/100 | 19/100 |
| Mean edit-content F1 | 0.52721 | 0.52721 |
| Changed articles | — | 0 |
| Paired exact gains / losses | — | 0 / 0 |

All 100 proposals abstained. The reasons were: 47 prose evidence items plus
18 malformed/unaligned tables (`not_aligned_table`), 26 aligned tables without
a transfer title, 7 aligned transfer rows without a safe stale clause, one
uncertain identity/destination, and one loan whose status remains uncertain.
The header-only manual review CSV is expected because there were no changed
outputs. This is a coverage failure for this narrow branch, not a failure of
the saved Qwen baseline.

## Where the baseline misses

The following uses silver `edit_index` and `reference_ids` **only after**
generation, as a diagnostic. Reference IDs are silver and may be incomplete.

| Target sentence and cited evidence | Articles | Exact | Misses |
| --- | ---: | ---: | ---: |
| Both matched | 66 | 19 | 47 |
| Sentence matched, citation did not | 14 | 0 | 14 |
| Citation matched, sentence did not | 11 | 0 | 11 |
| Neither matched | 9 | 0 | 9 |

Thus 47 of 81 silver-exact misses occur even when the selected sentence and
evidence item match the silver annotations. This is evidence that location
alone cannot solve the current exact-match gap. It is not proof that all 47
generated sentences are factually wrong. In those 47, 43 replacement sentences
have LCS F1 at least 0.8 against silver; 28 reach 0.9, but long shared sentence
prefixes can inflate LCS. Edit-content F1 reaches 0.8 on 22 of 47.

Illustrative errors:

- Row 134: baseline `AS Ain M'lila` versus silver `AS Aïn M'lila`; a name
  spelling/diacritic difference blocks exact match.
- Row 140: baseline adds an `FC` prefix to `Polissya Zhytomyr`; silver lacks it.
- Row 143: baseline identifies Gangwon FC but omits the loan relation present
  in silver; the cited league table lists the club but not clearly the loan.
- Row 189: evidence says only `Suwon`, baseline generates `Suwon Samsung
  Bluewings`, while silver says `Suwon FC`. The cited row does not disambiguate.
- Row 203: cited evidence says `Houston Dash`, baseline follows it, while
  silver says `Racing Louisville`; pursuing silver exact here may harm support.
- Row 229: baseline updates the club correctly; silver additionally changes
  `midfielder` to `winger`, a role absent from the cited transfer row.

These cases require separate scoring of silver exactness and evidence support.
Aliases, league names, loan clauses, and time need relation-aware treatment;
surface similarity or a generic second rewrite will not resolve all of them.

## Decision

Stop the V37 deletion-only rule and do not relax its evidence gate just to
increase the changed count. No result supports spending GPU time on that rule.
Do not use the reserved 682 articles for tuning.

The next architecture should be a **trained, evidence-conditioned claim plan
and sentence generator**, with the saved 14B output as a keep option. For each
candidate location, encode the target sentence and at least two evidence
items with item IDs and table column boundaries. Predict a short plan with
`entity, relation, old value, new value, status/time, cited item`; then
generate a replacement sentence, retaining unchanged article text by
deterministic splicing. Compare complete outputs with a verifier trained on
*real* generated candidate errors from training articles, including explicit
`unsupported new claim`, `old contradiction retained`, `missing supported
claim`, and `keep baseline` labels. The V27 synthetic-negative ranker lost five
baseline hits, so it should not be reused.

Before building that system, inspect a small stratified set of the 47
joint-matched misses and 34 location/citation misses for factual support and
silver disagreement. This is the cheapest way to define trustworthy training
targets and verification labels. A first GPU pilot should freeze the locator,
generate at identical locations on a fixed 30-row development cohort, and
report paired supported gains/losses alongside silver exact match. Only if it
adds supported candidates should a verifier or larger training run follow.
