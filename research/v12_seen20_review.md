# V12 500-step paired development review

Source: user-provided `revproof_v12_seen20_review.tgz`; 20 repeatedly inspected development articles. The evaluator labels V12 outputs `v11_*`.

V2 forced is exact on 5/20 and V12 forced on 4/20. All four V12 exacts are also V2 exacts. The V12 candidate exact upper bound is 4/20, so ranking cannot recover another exact on these saved candidates. Final outputs are identical in 10/20 cases. V12 returns the source unchanged on 3/20. The 69 unchanged-phrase rejections are candidate counts, not 69 articles.

Notable examples, all compared with the silver target, not an independent factual audit:

* 53665488: V2 is exact; V12 retains all sentence qualifications and uses “Roman Catholic Archdiocese of Mechelen–Brussels”. This is a plausible semantic success despite its differing wording; assess the added descriptor against evidence.
* 2898694: V2 changes the title and ordinal to the wrong book; V12 preserves Birdy but merely inserts a comma and does not perform the requested wording change.
* 27276873: V12 changes the constituency instead of the nationality.
* 30439348: both systems replace the current club with a different club when the target primarily adds role information.
* 15184203: both change the club to Birmingham City. V12 preserves “Championship”, which needs a temporal evidence check; V2 omits it.
* 43996224: both drop the initial accented letter from Újpest. This is a name fidelity failure.
* 49913512: both name Al-Tai and preserve the winger role with a different word order from the target.

The old V11 row-level review cannot be reused as V12 judgments. A blinded human assessment should independently rate complete revision, primary fact, and evidence support. This 20-item slice cannot establish a learning curve. The 500-step checkpoint uses about 2,000 sampled windows of 114,245 and leaves continuing training untested. A sensible next diagnostic separates minimal versus expanded windows and field formatting on fixed candidates and investigates Unicode generation before committing to a longer run. Semantic overlap and candidate recall do not prove support.
