# Frozen 300-article generator validation

Generation has already been tested on repeatedly inspected 20/100-article
silver development slices: V2 FLAN, trained Qwen3-8B, and trained Qwen3-14B.
The V21 Qwen3-14B candidate-conditioned editor reached 27/100 exact on the
inspected slice. The V25 locator's changes on that slice were small:
at eight candidates, 60/100 cited/reconstructable versus 62/100 for the old
locator; at sixteen, 69/100 versus 67/100. These are proposal coverage
figures, not editing outcomes.

Before another generator run, the 1,082 distinct development article IDs
were split without consulting their targets: 100 previously inspected IDs,
300 validation IDs selected by a fixed SHA-256 order, and 682 reserved IDs.
The split and input hashes are in `v25_frozen_development_split.json`.

V26 uses the trained V21 Qwen3-14B adapter, the original V2 sentence/evidence
selector and span locator, and the V16 span locator from the V21 baseline.
Candidate order is V2/V16 interleaving with eight candidates. The first generated nonempty
valid replacement is applied. An explicitly labelled gold-location/citation
oracle is generated separately. Results are written after every article so
an interrupted run can resume; model and split hashes are checked first.

The 300-article set is a less-inspected development validation set. It is
not a separate test distribution. The 682 reserved IDs must remain unused
until the model and evaluation choices are fixed. Silver exact match does
not establish factual support; a human review remains needed.
