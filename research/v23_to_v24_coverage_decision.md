# V23 result and next diagnostic

V23 raised the number of usable training articles from 790 to 1,740 by
adding 950 gold-location, cited-evidence positives **only on training
articles**. On the same 536 held articles, the unranked first candidate
was silver-reconstructable in 60 cases, V22's ranker in 58, and V23's
ranker in 61. V23 corrected 24 original misses and regressed on 23
original hits. This is effectively no measured improvement and does not
justify another expensive generator training run.

Only 127 of 536 held pools contained any cited, reconstructable candidate.
V24 separates misses into wrong sentence, missing cited evidence pair,
missing reconstructable span, and pair/span mismatch. It performs this
analysis on the same held training articles and separately on the 100
previously inspected development articles using the existing V2/V16
prediction files. The latter is diagnostic, not a blind benchmark.

No model is loaded or trained in V24. The output identifies which proposal
component deserves the next implementation effort. Gold target and cited
IDs are read solely by this offline diagnostic.
