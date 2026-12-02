# V35 review bundle: row-level decision and V36 data design

Archive SHA-256: `40d9ad211c9d3d59051dbdd7d9713334ae8b07ad1cf28240bc1a972b41ed8f44`. The archive contains 30 prediction rows and 50 train-only fact-plan audit examples. `analyze_v35_pilot.py` reproduces the mechanical counts in `v35_pilot_analysis.json`. The IDs and old/silver sentences align with the saved V34 review of frozen rows 101–130.

## 30B comparison

| Frozen rows 101–130 | Trained 14B | Zero-shot 30B | Unique 30B gain | 30B loss |
| --- | ---: | ---: | ---: | ---: |
| Correct silver location and citation, diagnostic | 5/30 | 5/30 | 1 | 1 |
| Saved predicted location and evidence | 3/30 | 2/30 | 0 | 1 |

Both conditions changed 13 sentences. The single new exact oracle case is row 129 (ID 1354151): 30B cleanly replaces Silk Road with Tea Horse Road when given the correct location. The actual selected location produces no exact update for that row. The predicted loss is row 122 (ID 59916718): 14B exactly adds Heredia province; 30B repeats “Costa Rica” and omits Heredia.

Selected-location changes reveal limited semantic complementarity:

- Row 116 (ID 55442181): 30B adds “Myanmar National League” to the correct Ayeyawady United club. The selected table names the player under that club in the league. This is a plausible complete semantic improvement over 14B's club-only output, subject to independent review.
- Row 127 (ID 31121374): 30B changes Jurassic to Tithonian, supported by the cited fossil list, but omits the silver's explicit “Late Jurassic”. Its complete-semantic status is unclear without adjudication.
- Row 130 (ID 54506321): 30B adds *The Package*, which appears in the cited filmography, but drops the old SNL Digital Shorts mention. This is a partial fact hit, not a complete update.
- Rows 105, 109, 110 and 128 change the wrong sentence. Row 123 follows 2008 road-race evidence, while the target is the 1996 Olympic road race. Row 125 corrupts the club/loan wording. Row 114 retains the old loan claim, whose continued validity is not established by the transfer row.

The possible row-116 semantic gain is offset by the clear row-122 loss. This is a provisional single-reviewer judgment, not a new semantic score. The model-size branch has no evidence for a deployable net gain and should stop here.

## What the 50 training examples say

The existing V35 surface audit assigns only 1/50 records to a labelled table field, 15/50 to a “text sentence”, and 34/50 to no single-unit surface record. Seven of those 15 “text sentences” are actually raw tables that the original parser failed to align. The new conservative parser aligns at least one cited table row in 16 of the 21 sampled articles with table evidence; it abstains on ragged or unmarked rows. Alignment alone does not establish that the row describes the right person, relation or time.

Examples expose why lexical support cannot be the sole training filter:

- Sample 9, Benjamin/Ben House: a `Joined → Eastleigh` field and a dated release table jointly support the new club. The old loan clause must be removed; copying the rest of the sentence unchanged would leave an outdated relationship.
- Sample 39, Tomislav Kiš: the row links his name to Seongnam FC, but the silver also says “on loan from Žalgiris”; the row alone does not express that loan relation.
- Sample 43, Oz Blayzer: the row's `From` and `To` columns identify the transfer, while the EuroLeague relation comes from the table title. One cell cannot express the whole edit.
- Sample 5, pizza: a cited item compares a flatbread to pizza. Its token overlap does not establish the silver statement that pizza is a leavened flatbread.
- Sample 45, Shaun Murphy: the cited result row names him as opponent of a runner-up. Treating a raw matching name as a winner without the table relation could invert the fact.

The full CPU audit found 33,960 distinct training articles, all with replacement labels. Only 8,621/33,960 have every novel content token in one cited item. On frozen300, the same proxy is 122/300. Those are conservative lexical counts, not a ceiling on semantic support. There is no supervised DELETE or INSERT label in these V2/V10 sources.

## Revised V36 pilot

1. Build **soft evidence records**: preserve raw cited text; when a table row is safely aligned, add its title and all `header: value` pairs. Abstain on ragged rows rather than guessing column positions. Keep multiple cited items available when one does not express the whole relation.
2. Select 2,000–5,000 article-disjoint **training-only** replacements with a strong subject/value relation. Balance tables and prose, short and long old sentences, numerics, and cases that require removing an old qualifier. Manually review a fresh 50 selected examples before GPU training. Exclude examples where the citation only happens to share a token with the target.
3. Train one small `REPLACE_SENTENCE` branch from the existing Qwen3-14B adapter. Input: old sentence with a marked suspect span, old context, raw evidence and aligned fields if available. Output: one revised sentence. A deterministic assembler copies every other article sentence. No gold new value or removal plan enters the inference prompt. For this pilot, train positives separately from any KEEP classifier to avoid the earlier KEEP collapse.
4. Evaluate the new branch at saved silver and predicted locations on the same 30 hard rows, with the frozen 14B span editor unchanged. Count unique exact candidate additions, paired losses, complete supported updates, and old contradictory clauses retained. Stop if it only paraphrases existing hits or loses supported edits. Only then consider ranking generated alternatives on a separate cohort.

This differs from V4/V10's earlier sentence editors through the stronger Qwen adapter, explicit suspect-span marker, table header–row serialization, and curation of old-qualifier-removal cases. Those differences are hypotheses to test, not evidence of an expected gain. The reserved 682 articles remain untouched.
