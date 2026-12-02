# V20 Qwen3-14B paired 100-row audit

Input: user-uploaded `v20_qwen14_seen100_predictions.jsonl`, SHA-256
`9c5898a7288d5a45de0257543a928386b2ebd3e9c89b8e24125303bc08749e1c`.
All 100 IDs and V2 predictions pair with the saved development data and V17/V19 runs.
This is an inspected silver development set.

- V20 predicted full exact: 21/100 versus V2 20/100 and V17/V19 23/100.
  Relative to V2, V20 gains seven IDs and loses six. Relative to V17/V19,
  it gains two and loses four; the aggregate result hides these swaps.
- With gold span and a cited reference, V20 gets 42/100 exact versus V17
  38/100 and V19 40/100. Relative to V17, eight oracle IDs are gained and
  four lost. Model scale improves some gold-input generations but is not a
  stable end-to-end improvement.
- Of the 42 oracle-exact IDs, only 21 are predicted-exact. Among the 21
  oracle-only IDs, the first candidate is in the gold sentence for 13,
  cites a silver reference for nine, and is exact-splice reconstructable
  with a silver citation for only two. A top-four candidate is reconstructable
  with a citation for four. The two reconstructable first candidates still
  generate the wrong silver phrase, so candidate location and conditional
  generation both contribute.
- Across all 100, the first candidate is cited/reconstructable for 38; one
  of the top four is for 53. These are retrospective exact-splice tests,
  not semantic editing upper bounds or factual-support judgments.
- The current first-valid policy generated only 109 of 400 candidate slots;
  99 trial outputs were syntactically valid. It selects V2 proposals in 94
  articles, V16 in five, and none in one. Syntax validity is therefore not
  a useful discriminator for most first candidates.
- The V20 training run selected 5,000 edits but encoded 3,190 examples:
  2,956 positive gold windows and 234 wrong-evidence negatives. It did not
  train on the actual V2/V16 candidate distribution; `max_variants=1` retained
  only the gold window. This is a distribution mismatch, not evidence that
  model scale alone or merely more epochs will reach 50/100.

Examples of V20 regressions from V17 on exact match: extra `the` before
`Nanjing Monkey Kings`; dropped `Australian club` before `Frankston Pines`;
added `KS` before `Cracovia`; extra `the` before `Downtown Houston`.
These need human evidence/semantic review before calling them incorrect facts.

Next diagnostic: generate every top-eight candidate on a 20-row pilot with
V20 and measure the retrospective exact output upper bound. If candidates
contain correct outputs but the selection is poor, improve ranking; if they
do not, train on reconstructable proposals and evidence-conditioned outputs.
Then evaluate a fixed system on article-disjoint data with human review.
