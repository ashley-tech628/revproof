# Focused V13, inspected 20-row diagnostic

Source: the two prediction JSONL files, protocol, and metrics in `revproof_v13_100_review.tgz`. These are previously inspected development examples, not a blind evaluation.

| Condition | Full silver exact / 20 | Edit content F1 |
| --- | ---: | ---: |
| V2 forced | 5 | 0.5601 |
| Untrained focused Qwen14 | 6 | 0.4677 |
| Untrained focused + V2 fallback | 7 | 0.5177 |
| 100-step focused Qwen14 | 5 | 0.4849 |
| 100-step focused + V2 fallback | 6 | 0.5349 |

Only five of twenty focused outputs differ between base and 100-step models. The sole lost silver-exact result is article 36222194: both versions identify the Nanjing Monkey Kings and Chinese Basketball Association, but the trained model adds “the” before the club name. This is a surface difference, not an obvious factual regression. In article 49913512, training removes an unsupported “Pro League club” qualifier from the Al-Tai replacement. The other changed rows (1078723, 2898694, 52531888) do not reach the target.

To estimate a location ceiling, each candidate's left and right text was held fixed, and the gold article was checked for an exact single-span splice. On this slice, the first candidate admits the gold revision in 7/20 cases. The union of the first two candidates admits it in 11/20; the extra four are IDs 7828837, 2898694, 31276607, and 4098790. In 9/20, neither candidate can produce the gold article with a single replacement. This is an exact-string reachability diagnostic; it does not rule out a different factually correct paraphrase.

Both base and trained V13 accept candidate 0 in 18 cases and fall back to V2 in two. Neither ever selects candidate 1. The untrained system plus fallback reaches all seven first-candidate exact-reachable cases. More generator training with this selection rule cannot raise silver exact above 7/20 on these rows, although it may improve semantic quality.

The prepared training set contains 5,267 out-of-fold wrong-evidence negatives, but it does not reproduce wrong V2 span proposals as negatives. Thus the current abstention task does not directly teach the model to reject a misplaced candidate whose evidence appears relevant.

The 100 optimizer steps exposed approximately 400 of 45,319 encoded examples (0.88% of one epoch), matching the reported epoch 0.00883. A 300-step stop would expose approximately 1,200 (2.65%). The large prepared corpus has not yet been substantially used.

Next experiment: score or generate for multiple V2 candidates, then select with a separately validated evidence-and-location ranker. Do not pick by gold match on these inspected rows. Evaluate the frozen candidate-selection protocol on new data and report both silver exact and blinded semantic/evidence review. Treat longer Qwen14 finetuning as a later generator ablation after candidate selection changes.

## V14 zero-shot multicandidate follow-up

The user ran V14 on the same inspected 20 rows with untrained Qwen14. The model selected candidate 1 ten times, yet the reranked result with V2 fallback was 6/20 silver exact and 0.5151 edit content F1, versus 7/20 and 0.5177 for the original first-valid system with fallback. The second-candidate choice loses one exact result at row 12; no exact gain is visible in the aggregate. The position ceiling remains 7/20 for the first candidate and 11/20 for the first two. Rows 1, 10, and 18 are among the extra exact-reachable second-candidate cases, but V14 did not match the silver article on them. Candidate selection alone is therefore insufficient: the second-candidate generations and evidence relationships need row-level inspection before another run.
