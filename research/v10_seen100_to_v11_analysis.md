# Why V2–V10 did not deliver the required gain

All numbers here are development diagnostics. Exact match with FRUIT's silver
target is not the same as factual support. The same 100 V10 rows had already
been used for model decisions, so they cannot serve as a blind result.

| Stage | Observed failure | Consequence for V11 |
| --- | --- | --- |
| V2 | 20/100 full exact on the paired 100; 48/100 had an exact predicted span with cited evidence, and 61/100 had a predicted span containing the silver edit with cited evidence | Retain its trained selector, locator, and infiller as the starting point. |
| V3 | Learned boundary proposals ranked only 56–57/100 exact spans versus V2's 65/100 on an earlier seen probe | Expand the existing windows deterministically; do not train another boundary ranker. |
| V4–V5 | Sentence rewrite learned KEEP too often; verifier changed exact count only from 4/20 to 6/20 on a seen slice | Keep the source sentence outside the edit window byte-for-byte. A surface verifier cannot create a missing correct candidate. |
| V6–V7 | Structured multi-edit plans failed syntactically or suffered span-location errors | Generate ordinary replacement text, not JSON, offsets, or multi-marker plans. |
| V8 | 3/20 exact; wrong copy placement and table-column relations | Copy source outside the window in code; continue to audit column choice separately. |
| V9 | 1/20 exact; 55 invalid field-copy markers among candidates | Remove field-copy syntax from the generation target. |
| V10 | 13/100 exact versus the paired V2's 20/100 after 3,000 steps; only 14/100 had an exact candidate anywhere | More training on whole-sentence targets was insufficient. Train a phrase infiller on the 36,507 extracted full-corpus edits instead. |

The paired V10 archive provides a sharper diagnosis. Among the 100 rows, 87
had the silver target sentence and cited evidence within V10's candidates, but
only 14 had any exact generated candidate. For the V2 candidate windows in
that same set, 61/100 contained the silver edit span with a cited evidence
item. Expanding every predicted window by 20, 40, or 80 characters raises
this *location-and-reference upper bound* to 75, 80, or 81/100. No gold label
is used to choose a window at inference. These counts say that boundary
expansion could remove a major bottleneck; they do **not** predict 80% exact
generation. The V11 experiment trains on both minimal and expanded windows
because simply enlarging a V2 prompt would change its input distribution.

V10 was exact on 0/11 numeric rows, as was V2 on the paired rows. In five of
these 11 rows, the novel silver number did not occur in any silver-cited
evidence item. This is an evidence/annotation ceiling for those rows under the
given input, not a problem solvable by extra gradient steps. A revision that
correctly matches the requested change can still count as textual revision
success under the user's broader criterion; record evidence support as a
separate field. Report numeric edits separately and inspect table relations
manually.

V11 remains a targeted experiment, not a verified solution or a guarantee of
60% exact match. The go/no-go decision is a paired comparison on the same
saved V2 predictions, followed by a new unseen set if it wins.

Related methods: [FRUIT](https://aclanthology.org/2022.naacl-main.269/),
[EdiT5](https://aclanthology.org/2022.findings-emnlp.156/), and
[FELIX](https://aclanthology.org/2020.findings-emnlp.111/).
