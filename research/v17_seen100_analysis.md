# V17 DataHub 5k: paired seen-100 diagnosis

The 100 article slice is previously inspected silver development data. These are
string exact diagnostics, not a blind test or a factual-support assessment.

| Condition | Full exact | Mean edit-content F1 |
| --- | ---: | ---: |
| V2 forced | 20/100 | 0.4966 |
| V17, V2 candidate first | 23/100 | 0.4682 |
| V17, V16 candidate first | 16/100 | 0.4206 |
| V17, gold location and cited evidence | 38/100 | 0.6900 |

V17 gained seven exact articles over V2 and lost four, for a net gain of three.
The V16-first run has no exact article absent from V2-first and loses seven of
V2-first's exact articles. The generator is better when supplied a gold span and
citation, but the current first-valid inference path does not preserve that gain.
Of the 38 oracle-exact articles, 15 are missed by V2-first prediction.

The V2-first run evaluated only 117 of 400 pooled candidate positions, choosing
V2 first in 90 articles and V16 in eight. Its first candidate matches the gold
sentence, exact span, and oracle citation in 29 articles. For the 15 oracle-exact
but predicted-inexact articles, the first candidate has a different sentence in
seven cases and the right sentence but different span in eight. The selected
candidate matches both gold span and oracle citation in 30 of 97 articles with a
valid oracle citation and a selected edit. These are retrospective comparisons;
gold fields are not available to a deployable selector.

Across the paired V2 and V16 candidate lists, the first four interleaved
proposals contain an exact gold location and one gold reference in 41/100
articles; the first eight cover 49/100. This is a candidate coverage diagnostic,
not a strict upper bound on full exactness: alternative spans or citations can
sometimes produce the same final article. Still, a reranker alone cannot use a
gold proposal absent from the pool.

The existing training run used 2,956 positive edits and 234 older-evidence
negative examples (798 steps). The exhaustive first-20 follow-up found 73 valid
responses among 80 proposals. First-valid scored 4/20, maximum normalized
conditional likelihood 2/20, and retrospective best-of-four 5/20. The latter
is an oracle diagnostic, not a deployed score. Likelihood reranking is rejected.
The next controlled pilot keeps the V17 prompt and 5k edit selection while
adding same-evidence wrong-location negatives on single-edit articles. It tests
whether the model can abstain on irrelevant candidate positions before scaling
the training corpus. Further generator training may improve the 38/100 oracle
result, but it will not by itself solve location coverage. No silver label
enters a deployable selection rule. Human semantic and evidence-support
judgments remain blank in `results/v17_seen100_manual_review.csv` for
independent review.
