# V38 rows 231–260 review and V39 confirmation decision

The user-supplied V38 archive has 30 paired rows and the exact expected V26
data, split, and code hashes (the baseline predictions file is not locally in
the repository, but the separate user attachment has its recorded SHA-256).

## V38 result and factual review

The fixed V38 likelihood rule changes 12 of 30 full articles. Silver full
exact rises from 6 to 8: two paired gains, zero paired exact losses, and an
oracle candidate union of 9. Mean edit-content F1 moves only 0.5152→0.5184.
This is a positive candidate-selection signal, not yet a factual-success
result. Ten switched articles remain nonexact.

| Frozen row | Observation |
| --- | --- |
| 237 | Correctly selects Birmingham Legion FC; the selected citation lists `Brett (BHM)`, so team-code interpretation deserves manual confirmation. |
| 244 | Correctly selects Centaurus for WASP-15; the table directly pairs `Designation: WASP-15` with `Constellation: Centaurus`. |
| 233, 241, 247, 258, 259 | Switches to a different sentence without resolving the silver target edit; several cited items are only topically related. |
| 235 | Keeps the old Saudi league for a player moved to Lyon, a clear stale relation. |
| 245, 248 | Keeps old `on loan from` clauses after changing clubs; the cited rows do not establish that those loan relations still hold. |
| 254 | Says `Spanish club Trabzonspor`; this is a concrete contradiction introduced by leaving a source modifier outside a shorter edit span. |
| 242 | Adds a cast member listed in evidence but does not realize the complete silver change; evidence support of the overall update remains unclear. |

Thus the raw V38 selector cannot be promoted despite its two silver gains.
The harmful cases identify two predictable mechanisms: moving to an unrelated
sentence, and shortening the edit so an old relation survives.

## V39 policy and validation

V39 filters candidate edits **before** applying the same V38 mean-token-log-
probability margin of 0.02. It rejects a disjoint span in the same sentence,
source text left outside the edit containing a loan, league, division, club,
or proper-place qualifier, or an old loan relation restored without explicit
loan evidence. A different sentence is allowed only when a literal replacement
value appears in an aligned table row that also contains an entity from that
sentence. The highest-scoring remaining candidate competes with the saved
14B baseline. These are surface checks, not entailment guarantees.

A CPU replay on already inspected data gives:

| Cohort | Baseline exact | V39 replay exact | Switches | Edit F1 baseline→V39 |
| --- | ---: | ---: | ---: | ---: |
| Frozen first 100 | 27 | 29 | 19 | 0.5047→0.5114 |
| V38 rows 231–260 | 6 | 9 | 7 | 0.5152→0.5674 |

The latter replay is **posthoc development**: it helped define the gate and is
not an independent score. It retains the two V38 silver gains and recovers a
third at row 235 by filtering out a shorter edit that left the Saudi league;
the next-best candidate covers that obsolete clause. Four other switches are
still nonexact. Row 248 changes `Oostende` to `KV Oostende`, a plausible name
variant. Row 241 changes the definition of power walking based on a comedy
sketch, row 242 invents a lyricist from a music-related page title, and row
258 edits a party acronym without completing the silver update. The gate is
therefore only a pilot selection heuristic, not an evidence-support verifier.
The first-100 replay still has 19 switches, so human support review remains
important.

The V39 DataHub code freezes this policy and runs the same generator at three
additional positions on the still-unused frozen validation positions
**261–300** (40 articles). It checks exact model lineage and resumes each
completed row after interruption. The reserved final 682 articles remain
untouched. Report achieved paired exact gains/losses, union upper bound,
edit-content F1, and manually audit every switch. If confirmed gains remain
small, prioritize a trained comparator on *real train-only generated errors*
and a relation-aware sentence generator; a larger zero-shot model or more
unconditional location search has weaker evidence from V27–V38.
