# V27 frozen-development fusion pilot: 30-row audit

Source: `v27_fusion_seen30_predictions.jsonl`, SHA-256
`d0f2c081f528659ac824bc2d6deb03ab7eec4609100f0a8cf62c8c5bff465acd`.
The paired Qwen rows were checked against the saved V26 frozen-300 file.
These are silver exact-match diagnostics on the first 30 frozen validation IDs.

| Condition | Full exact / 30 |
|---|---:|
| Saved Qwen V26 output | 9 |
| Union of Qwen, T5Gemma, literal-copy candidates (oracle selection) | 9 |
| Trained V27 ranker selection | 4 |

The ranker selected Qwen 20 times, zero-shot T5Gemma 9 times, and the copy
branch once. All five lost exact matches were Qwen-correct cases replaced by
T5Gemma. T5Gemma produced 24 unique candidates on 18 articles; one was
exact, duplicating a Qwen-exact result. Eight contained literal `<edit>`
markup, and at least four contained other copied formatting artifacts. The
copy extractor produced 59 candidates and no exact revision. Among the
articles with each branch available, the best T5Gemma and best copy candidate
never exceeded Qwen's edit-content F1; this is a posthoc comparison, not a
deployable selector.

The Qwen-predicted location matched the silver target sentence on 21/30
articles; its exact span boundaries matched on 7/30. Different boundaries
can still reconstruct the target, so 7/30 is not an accuracy ceiling.
Nevertheless, sharing one predicted location sharply limits branch diversity.
The copy extractor frequently selected page labels or unrelated values (e.g.,
`Fee`, `Club`, `Table`) because it ranked surface proximity without a relation
extractor. The ranker's 80/83 train-held result used synthetic negatives and
did not transfer to actual T5Gemma outputs.

Decision: do not extend this configuration to 100 articles. Reject markup
and unsupported copy values in any future candidate generator; keep Qwen as
a safe fallback. Neither repair can improve exact match on this 30-row pool,
because its union already equals Qwen. The next decisive diagnostic is to
generate on multiple *distinct predicted locations* and measure candidate
union before training a selector. An independently FRUIT-trained T5Gemma
branch is a later test; zero-shot failure here does not evaluate its trained
potential. Keep the 682 reserved final articles untouched.
