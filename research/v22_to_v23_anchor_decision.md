# V22 result and V23 controlled ranker test

V22 collected eight V2/V16 location and evidence proposals on each of 5,000
training articles that were excluded from the V2, V16, and V21 training sets.
The deterministic article split left 536 articles for an internal holdout.
On those 536, 127 had any silver-reconstructable cited proposal, 60 had one
first in the original order, and the trained ranker put 58 first. V22 does
not justify another Qwen generation run.

The V22 proposal-only ranker also discarded 3,674 of 4,464 non-held articles
because they lacked either a positive or a safe negative proposal. V23 tests
one specific remedy: for a training article with no positive proposal, add
one cited silver span that can reconstruct the old-to-target edit, if such a
span exists. The candidate representation still contains only the old
sentence, marked span, and evidence. The anchor is never inserted in the
held pool or development data. The same 5,000 saved V22 proposal rows, same
held split, same RoBERTa model, and same training settings are used.

Report the number of additional training articles and compare held top-one
reachability with V22's 60/536 original-order and 58/536 learned-rank result.
The held pool upper bound remains 127/536: ranker training alone cannot
reach 50% accuracy on this held distribution. If V23 helps, evaluate on a
separate untouched candidate sample before another generator run. If it does
not, work on proposal coverage and the mismatch between full V10 training
edits and the selected short-span development sample.

Silver reconstructability and citation are not factual-support judgments.
