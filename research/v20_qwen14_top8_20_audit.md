# Qwen3-14B exhaustive top-eight audit

Input: user-uploaded `v20_qwen14_top8_all20_predictions.jsonl`, SHA-256
`036853200906a0df22a89f56bd39e4b419d7023950fa417dc83006098e74421c`.
The 20 article IDs pair with the stored V2 predictions and FRUIT development
rows. This slice has been inspected repeatedly and is diagnostic only.

## Exact-match failure decomposition

| Category | Articles |
| --- | ---: |
| First candidate selected exact | 4 |
| An exact generated candidate exists but is not selected | 3 |
| Silver-cited exact-splice candidate exists; no generated candidate is exact | 7 |
| No silver-cited exact-splice candidate in top eight | 6 |

The three unselected exact outputs occur at ranks 3 (article 36222194), 6
(49625783), and 8 (57877408). The current first-valid policy reaches 4/20;
mean token log probability reaches 3/20. An ideal retrospective selection
over these saved outputs reaches 7/20. Seven of the 14 articles with a cited
exact-splice-capable candidate still have no generated exact output. Thus a
new reranker alone cannot solve most strict-match failures.

Of 158 generated candidates, 142 are syntactically valid, 12 have an invalid
replacement, and four are KEEP. The first candidate is syntactically valid
but fails the retrospective cited exact-splice test in 15/20 articles.
This supports training on actual proposal boundaries and evidence contexts,
not merely increasing model size or duplicating gold-boundary examples.

## Silver exactness versus useful editing

The `no cited exact-splice candidate` category is not a semantic ceiling.
Article 49913512 changes Ali Awagi's club to Al-Tai, supported by the cited
transfer table, while the silver target has an awkward repeated `for`.
Article 37889509 changes Matthias Rahn's club to Energie Cottbus but keeps
the old sentence's word order; the cited transfer row supports the club.
Article 15184203 changes George Friend's club to Birmingham City, supported
by the cited transfer row, but also adds `EFL Championship`, which that row
does not itself establish. These cases need separate labels for correct
primary update, unsupported qualifier, and overall complete revision.

The full 100-row V20 run was 21/100 exact, versus V17/V19 at 23/100 and V2
at 20/100. The top-eight pilot cannot estimate population semantic accuracy.
The next evaluation should blind the system identity and independently score
all paired 100 outputs for primary fact, evidence support, completeness, and
unrelated changes. Then train a candidate-conditioned generator on proposals
sampled from the actual V2/V16 training distribution; evaluate both strict
exact and human-reviewed semantic outcomes on article-disjoint data.
