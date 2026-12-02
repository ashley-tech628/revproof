# V36c transfer-only 50-step pilot: paired review

Source: `v36c_hard30_review.tgz` supplied by the user. Its protocol contains
the same frozen rows 101–130 and baseline hash used by V34–V36. Recomputed
counts are in `results/v36c_hard30_analysis.json`. This is inspected silver
development, not final held-out testing or a factual-support score.

| Condition | All 30 baseline → V36c exact | Paired gains / losses | Edit F1 | Transfer 8 baseline → V36c exact | Transfer 8 edit F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Oracle location/evidence | 5 → 6 | 2 / 1 | .593 → .628 | 1 → 1 | .777 → .768 |
| Predicted location/evidence | 3 → 2 | 0 / 1 | .370 → .432 | 1 → 1 | .680 → .756 |

The fixed transfer subgroup is frozen rows 101, 103, 111, 114, 115, 116,
120, and 125. No transfer row gained exact match. Oracle gains at rows 126 and
129 concern a music act and a road, outside the trained transfer mechanism.
The oracle and predicted exact loss at row 122 is a supported paraphrase of
the correct location, so exact-match loss overstates a semantic loss there.

The transfer subgroup has limited semantic signal. At row 114, predicted V36c
removes the stale `on loan from Al-Nassr` clause after the transfer to Al-Batin;
the baseline retains it. At row 103, V36c drops the clearly stale `Major League
Soccer` qualifier after moving to Dundee United, but it does not add the
silver `Scottish Premiership` qualifier. At row 120, it removes an extra `FC`
before Shabab Al Ahli. Row 125 never reaches generation: the prompt is 520
tokens, eight over the declared 512-token limit.

The adapter also changes 19 of 30 predicted outputs. Some changes are unsafe
or irrelevant to the cited evidence: row 104 adds a film cast absent from the
citation; row 107 changes the website owner to Paramount Global although the
citation only lists the site as a former CBS Interactive property; row 113
turns a patron into a governor; row 124 says a novel had been filmed *three*
times before the 1936 film when the cited list contains only two earlier
films. Edit F1 rises despite these failures, so it cannot be used alone to
approve the model.

## Decision

Stop V36c at 50 steps. Do not deploy this adapter or extend training on its
157 examples. The pilot offers a small transfer-specific content improvement
but no exact-match gain where it was trained, and it perturbs unrelated edits.
The result does not disprove structured sentence editing: the training pool is
tiny, has known malformed/uncertain labels, and the hard-30 transfer subgroup
has only eight cases.

Next low-cost architecture test: parse an explicit table relation into
`player, old club, new club, transfer status`, generate a bounded replacement
candidate, and keep the frozen 14B baseline outside that narrowly detected
case. Enforce entity identity and loan-status checks before allowing the new
candidate. Compare paired gains/losses and evidence support on a predeclared
slice, without using silver gold to select the candidate. Keep the final 682
reserved articles untouched. Address prompt length by preserving the relevant
row and trimming irrelevant evidence sections, then check the new policy on
less-inspected development data.
