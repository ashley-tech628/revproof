# V16 Colab locator pilot: paired 100-row review

Input: `revproof_locator_v16_colab_review.tgz`. The run trained
`FacebookAI/roberta-base` as an evidence-conditioned extractive span locator
for one pass (274 optimizer steps, 237.9 seconds). It selected 3,096 edits
from one official FRUIT training shard: 2,582 positive encoded views, 1,663
other-sentence negatives, and 138 older same-subject wrong-evidence negatives.
The encoder skipped 1,082 individual cited views for insufficient surface
support and 516 views because the gold character span did not map to tokens.
These are view counts, not distinct article counts.

## Original probe output

| Condition | Top-1 exact splice reachable | Any of up to 8 reachable |
| --- | ---: | ---: |
| V2 candidates | 46/100 | 73/100 |
| V16, V2 predicted evidence | 50/100 | 79/100 |
| V16, silver cited evidence | 53/100 | 78/100 |

The V16–V2 paired top-1 differences comprise 18 gains and 14 losses. For
top-8 reachability, there are 14 gains and 8 losses. These are small net
differences on inspected development data; the top-1 McNemar exact binomial
test has p=0.597, and the top-8 test p=0.286. These diagnostics do not measure
generated revision accuracy.

## Metric flaw identified in the review

The original probe allowed 48-token proposed spans, including almost whole
sentences. An exact splice is then trivially reachable for many edits: row
31276607, for example, marks almost the entire Ian Ayre sentence and counts
it as reachable. Among 100 V16 predicted-evidence top candidates, 24 exceed
80 characters; 116 of the 444 stored candidates exceed 80 characters. This
weakens the interpretation of 50/79 as a location gain.

An offline post-filter of the stored top-eight candidate lists to 80
characters yields V16 43 top-1 and 61 any reachable; applying the same limit
to the stored V2 list yields 46 top-1 and 70 any reachable. The V16 lists were
truncated *before* filtering, so this offline result may undercount shorter
V16 candidates outside the stored eight. A corrected probe must filter before
ranking and truncation, using 32 tokens, 80 characters, and more span
proposals per evidence pair. `probe_locator_v16.py` now does that. The trained
model can be reused; no new training is needed for this correction.

## Interpretation for the next stage

The one-shard pilot does not establish a meaningful location improvement over
V2. Silver evidence versus V2-predicted evidence also differs little in this
probe, although the oracle reference set is noisy and the two candidate sets
are not identical. The corrected short-span probe is needed before deciding
whether to scale the locator or instead train the evidence-bound replacement
generator. The 516 unmappable training views should be investigated before
scaling, especially boundary whitespace and tokenizer-offset handling.

## Corrected 80-character probe

The user reran the trained model with a maximum of 32 tokens and 80
characters per span, filtering before top-eight ranking. Paired results:

| Condition | Top-1 reachable | Any of up to 8 reachable |
| --- | ---: | ---: |
| V2 | 46/100 | 70/100 |
| V16 with V2-predicted evidence | 46/100 | 70/100 |
| V16 with cited evidence | 47/100 | 69/100 |

At top one, V16 gains 14 articles and loses 14 relative to V2. At top eight,
it gains 11 and loses 11. The union of their two top-eight candidate sets is
silver-exact-splice reachable for 81/100 articles (70 common-or-V2 plus 11
V16-only); this is an *oracle pool* coverage number, not a deployed score.
The saved V2 forced edits are full-silver-exact on 20/100 articles. Thus the
remaining distance between pool coverage and final exact revisions includes
candidate selection, replacement generation, and evidence relation errors.

Decision: do not scale this locator unchanged. Preserve both candidate
sources, then train/evaluate a candidate-level evidence and replacement model
on out-of-fold training proposals. Do not fit a chooser to the 100 inspected
development labels. A generator must be trained and evaluated with the same
candidate/evidence serialization, with explicit outdated-vs-current relation
examples. Keep semantic and factual-support review separate from silver exact.
