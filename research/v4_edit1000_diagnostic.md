# V4 edit-only 1000-step checkpoint: seen-20 diagnostic

Input: `revproof_v4_edit1000_diagnostics.tgz`, archived from DataHub. Both files
use the same 20 previously inspected development IDs. This is a debugging
slice, not a fresh holdout result.

| Condition | Silver exact | Changed | Correct sentence |
| --- | ---: | ---: | ---: |
| Oracle cited pair, raw first answer | 6/20 | 14/20 | 19/20 |
| Oracle cited pair, archived verifier | 3/20 | 9/20 | 9/20 |
| Selector + generator, raw first answer | 5/20 | 14/20 | 17/20 |
| Selector + generator, archived verifier | 4/20 | 14/20 | 11/20 |

The oracle condition uses the silver sentence and evidence pair. It is an
upper-bound diagnostic and must not be compared as a deployable system. The
selector included the gold sentence among its candidate pairs for 20/20; the
gold reference pair was available for 19/20 in the prior diagnostic. The
generator now makes edits, unlike the mixed KEEP/EDIT model, but exact matches
and factual reliability remain low. Numeric exact was 0/2.

Manual review found three raw silver-exact edits rejected by string-level
verifier errors: page-title underscores in IDs 28645469 and 43511708, and a
character-level common suffix that truncated `Penrith Panthers` in ID
54323971. Several table rows contain empty cells; the old parser discarded
them and often could not align headers and values. The verifier now preserves
empty cells while keeping the **generator's trained prompt formatting
unchanged**.

An offline recheck of the saved answers yields 5/20 oracle exact and 6/20
end-to-end exact. These are post-hoc numbers on already inspected IDs, not a
new model result. The recheck also accepts unsupported edits. For example,
one candidate changes a claim about the 2006 championship while citing a
table of runners-up; another adds `Hustadvika` to an unrelated World War II
population sentence from a geography snippet. Lexical presence and table
field matching cannot establish the relation or temporal validity of a
claim. One verified edit also made `Shogakukan` its own rival. These are
material errors even where silver exact is not available.

Next architecture experiment: keep the generator checkpoint, require it to
name the specific old claim and proposed new claim, identify the row/column
or source passage supporting the change, and have an independent verifier
judge the *relation* and *time context* before applying it. Train that
verifier with positive evidence and hard negatives such as runner-up/winner,
manager/team, origin/destination, adjacent dates, and unrelated numbers. The
verifier should return `abstain` on uncertain evidence. Measure exact match,
modified fraction, support rate by blind human review, and numeric and short
edit subgroups separately on a fresh development slice. Do not tune on the
frozen 100 using these 20 outcomes.
