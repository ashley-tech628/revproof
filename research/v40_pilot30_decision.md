# V40 first 30 train articles: stop before ranker training

DataHub V40 candidate collection completed 30/30 train articles. The trained
Qwen baseline was silver exact in 15; the candidate union was also 15, with
zero new exact edits. The prose plan passed structural checks in 21 rows and
produced 15 distinct full revisions. The table branch produced none. These are
train articles and may overlap the generator's own training data, so 15/30 is
not a generalization estimate.

An independent CPU probe used the locally supplied V26 frozen-300 predictions
at **their saved predicted locations** and the matching development data.
V26 predictions SHA-256:
`6fa4e8932d851469f0faac2c3a38a50a1c76f40d4b8589c5695c974b2f6debd9`.
Development data SHA-256:
`2f936e89ae8e998d65d0cbc2ea97dad5aaf4693d7b58021cfc181fa9aa7cb09e`.
Table evidence was aligned in 96/300 predicted locations, but the conservative
V40 table branch produced candidates in only 7 articles. Two candidates were
silver exact; both articles already had an exact Qwen baseline. Three other
articles had an exact baseline and a nonexact table candidate. A diagnostic
change allowing a bare `for` before a transfer-table club yielded 10 candidate
articles and three exact table outputs, still **zero incremental exact**; that
change was reverted and is absent from the upload.

Decision: do not spend GPU time on the 200-row comparator collection yet. The
model cannot select an answer absent from the candidate union, and the table
branch's rare outputs may cause paired losses. Review the 15 distinct prose
revisions in `runs/v40_real_train_pool/manual_review.jsonl` for semantic
improvements that silver exact misses, factual regressions, and prompt/schema
failures. Based on that review, either change the branch to address a specific
error type or retire this branch. Do not interpret these silver counts as
factual support.
