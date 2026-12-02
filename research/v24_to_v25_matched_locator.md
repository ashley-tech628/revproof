# V25: matched short-span locator pilot

The V24 seen-development diagnostic found 62/100 cited, reconstructable
edits in the first eight combined V2/V16 candidates. A budget sweep reached
67/100 at sixteen candidates and did not improve at 24 or 32. Within the
first eight, 16/100 missed a reconstructable span even though the target
sentence and cited pair were present. Re-ranking alone cannot recover them.

The old V16 RoBERTa span model used 2,000 V2 edits and 3,000 general V10
edits. The 100 inspected V2 development examples all have a bounded gold
span, while only 293/536 articles in the V10-based V22 holdout have one.
V25 therefore trains the *same QA architecture* for one pass on 4,000 V2
edits and up to 10,000 article-disjoint V10 edits selected for a cited,
reconstructable span of at most 80 characters. Selection uses training
targets only. The development article IDs are excluded as before.

At evaluation, the V2 prediction file and pair budget are fixed. The new
model makes 16 V16-style span proposals per article. We compare old versus
new candidate pools at budgets 4, 8, 16 and 24, reporting paired gains and
losses and the sentence/citation/span miss breakdown. Equal-budget results
isolate the changed locator; the larger budget shows the value of extra
proposals. This measures silver candidate coverage, not generated edits or
factual support. Only a clear paired coverage gain should trigger another
Qwen generation evaluation.
