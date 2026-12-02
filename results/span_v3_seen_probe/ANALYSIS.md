# V3 boundary ranking: seen-development screen

User-run UCSD DataHub terminal output supplied 2026-11-08. These are the
**original 100 already inspected** FRUIT-WIKI short-span silver development
IDs. The next frozen 100 IDs and the later-period gold test were not used.
This record is based on terminal summaries, not a full downloadable result
archive or an independently rerun GPU model.

| Eight-candidate method | Exact silver gold span in candidate set |
| --- | ---: |
| V2 original order | 65/100 |
| V3 local-neighbor ranker | 56/100 |
| Hard-negative ranker initialized from v3 | 57/100 |
| Four v2 plus four learned-ranker hybrid | 69/100 |

The expanded, **unranked** candidate pool contained the gold span in 77/100.
The selector's top six pairs included the gold sentence in 92/100. The
initial ranker gained five spans and lost 14 against v2; the hard-negative
ranker gained four and lost 12. The 16-candidate union with the hard-negative
ranker reached 69/100. These are candidate-recall diagnostics, not generated
replacement accuracy or factual-support measurements.

The hard-negative mining run processed 10,109 train rows and found the gold
span somewhere in its proposal pool for 8,889. It saved 121,308 negative
candidate examples. The trainer encoded 9,965 positive and 119,580 negative
examples, trained 129,545 total examples for two epochs in about 1,475
seconds, and reported train loss 0.192. Its seen-development top-eight span
recall was 57/100. Training loss does not override the failed candidate
recall screen, and the class balance and heuristic reference labels may
contribute to ranking error.

The predeclared rule in `research/datahub_span_v3_hard.md` required exceeding
the 69/100 hybrid before opening the next frozen 100 IDs. The hard-negative
ranker did not meet that rule. Do not run or report a v3 frozen-set edit
comparison from these weights. Keep the frozen IDs untouched for a more
promising editor.

This branch does not address the previously measured replacement bottleneck:
on the prior v2 frozen slice, 27 of 80 nonexact edits already had the exact
gold span among candidates but not the gold replacement phrase at that
span. The gold-location-and-reference infiller diagnostic reached 44/100
full exact, while the deployable forced pipeline reached 20/100. The next
experiment should isolate replacement generation and evidence support,
including numeric or multiword updates, and compare generated outputs with
a blinded factual audit. These silver metrics do not establish that the
reference edit itself is supported by supplied evidence.
