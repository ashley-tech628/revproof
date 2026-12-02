# V11 500-step pilot: paired 20-row failure audit

Source: user-uploaded `revproof_v11_seen20_review.tgz`. These 20 silver
development rows have been inspected repeatedly. The judgments below are a
transparent, nonblind assessment of whether the requested textual revision
was made. They are not a factual-reliability benchmark.

## Measured result and implementation error

| Measure | V2 | V11 saved | V11 after offline boundary-space repair |
| --- | ---: | ---: | ---: |
| Exact full revision | 5/20 | 3/20 | 4/20 |
| Exact candidate anywhere | — | 4/20 | 4/20 |
| Clear requested revision under generous semantic review | 10/20 | — | 9/20 |
| Additional partial/uncertain revisions | 2/20 | — | 1/20 |

The generation helper strips leading and trailing whitespace from the decoded
phrase. A widened edit window can include those spaces, so stitching the
phrase back caused `thelarge`, `isa`, and `Leftto`. Restoring the source
window's boundary spaces changes 14 of the 160 saved candidate strings. It
repairs ID 3390200 exactly, raising V11 from 3 to 4 exact without another
model run. It also lets the unchanged-phrase check reject four additional
true no-ops; 65/160 candidates now simply reproduce the old window.

The silver target sentence and cited evidence lie within a V11 window in
17/20 rows, yet only 4/20 rows have any exact candidate. Ranking cannot fix
the other 16. After repair, V11's four exact rows are all among V2's five;
there is no unique exact V11 gain on this pilot. At 500 optimizer steps the
model saw about 2,000 of 68,436 encoded windows (roughly 3% of one epoch),
so this pilot does not establish the final learning curve. It does establish
that further training should not be justified by the 80/100 window coverage
figure alone.

## Row-level semantic review

`yes` means the requested substantive change is present, allowing natural
paraphrase, retained true context, punctuation and citation differences.
`partial` means the main entity or spelling changed but a requested relation
or second change remains unresolved. `no` includes no-op, wrong sentence,
wrong entity, or distorted context. These are one-reviewer judgments.

| ID | V2 | V11 repaired | Reason |
| ---: | :---: | :---: | --- |
| 7828837 | no | no | Coaching role was not updated. |
| 30245101 | no | no | V2 edits another sentence; V11 keeps the old one. |
| 1078723 | no | no | Both miss the `ostomy system` sentence. |
| 49913512 | yes | yes | Both identify Al-Tai; word order differs from silver. |
| 53665488 | yes | no | V11 removes the `Common Observance` qualification. |
| 27276873 | no | no | V11 changes the constituency instead of nationality. |
| 2898694 | no | no | V2 changes the novel; V11 leaves the requested wording unchanged. |
| 36222194 | yes | yes | Exact basketball-team update. |
| 52531888 | yes | yes | Correct expanded party name; silver's `(Anova)` acronym is omitted. |
| 31276607 | partial | partial | Nashville SC is identified, but `expansion` remains and the MLS description is incomplete. |
| 49625783 | partial | no | V2 normalizes one of two Romanian diacritics; V11 makes no change. |
| 57877408 | yes | yes | Exact club update. |
| 54877092 | no | no | Wrong boxing fact; V11 also truncates Thai text. |
| 3390200 | yes | yes | Exact league update after boundary-space repair. |
| 37889509 | yes | yes | Correct club and position with different word order. |
| 30439348 | no | no | V11 substitutes a historical club rather than preserving Kisvárda. |
| 37994617 | yes | yes | Exact NFL team update. |
| 4098790 | yes | yes | `manager` and `head coach` express the same role; correct club. |
| 15184203 | yes | yes | Birmingham City and `left back` express the requested new club and defender role. |
| 43996224 | no | no | Both render `Újpest` as `jpest`, losing the initial letter. |

## Decision

The whitespace repair is necessary and is implemented in the V11 evaluator.
An offline recheck script applies it to saved predictions, so this 20-row
diagnostic needs no GPU rerun. The remaining failure is chiefly generation:
no-op windows, unnecessary rewriting of unaffected context, and choosing a
historical or neighboring table relation. V11 at 500 steps has no demonstrated
advantage over V2 under exact or generous semantic review. Preserve V2 as the
current best system and hold further V11 training until a revised generator
objective has a credible test beyond this seen slice.
