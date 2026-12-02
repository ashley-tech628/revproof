# V2 short-span continuation: paired 20-row audit

Source: user-uploaded `revproof_v2_refine_seen20_review.tgz`, with the same 20
previously inspected FRUIT development IDs as the V11 pilot. The original V2
outputs match the prior archived row-level review exactly (20/20).

| Measure | V2 | V2 continued for 1,000 steps |
| --- | ---: | ---: |
| Exact full article | 5/20 | 5/20 |
| Exact with gold span and citations (oracle diagnostic) | 8/20 | 8/20 |
| Clear complete requested revision, generous one-reviewer judgment | 10/20 | 10/20 |
| Additional partial/uncertain requested revisions | 2/20 | 2/20 |
| Selected final revisions identical across systems | 19/20 | 19/20 |

The continuation saw 13,370 newly encoded short edits and replayed 9,965 V2
examples in its 23,335-example training set. Training stopped at global step
1,000 (0.171 epoch). The saved 20-row diagnostic has 143 candidates; 28
candidate phrase strings changed, but 19 selected final revisions did not.
There is no exact, complete-semantic, or partial-semantic gain on this slice.

The only different selected revision is ID 2898694. V2 wrongly changes the
book to `second novel Dad`; the continued model wrongly changes it to
`second novel Birdy`. The requested revision preserves `first novel Birdy`
and changes `film by the same name` to `film of the same name`. Both fail.
The two oracle-location output differences (IDs 2898694 and 54877092) also
remain incorrect. No previously unsuccessful row becomes successful.

The 10 complete revisions and two partial cases are inherited from the prior
V11 paired audit, under the frozen rubric in `semantic_success_protocol.md`.
They are nonblind silver-development judgments, not a fresh or factual-support
benchmark. The first 20 provide no justification for spending another several
hours on the same continuation. Do not evaluate the frozen new 100-ID slice
to select this checkpoint. Preserve V2 as the current best system.
