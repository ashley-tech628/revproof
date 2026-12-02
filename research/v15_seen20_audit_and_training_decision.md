# V15 open-span audit and next training decision

This audit uses `revproof_v15_seen20_review.tgz` and the corresponding
`revproof_v15_inputs.tgz`. It examines the same 20 development articles
inspected in earlier pilots. The Qwen3-14B V15 system is zero-shot; its
`gold_used_in_prompt` field is false. This is a retrospective inspection, not a
blind benchmark or a factual-support certification.

## Observed result

| System | Full silver exact | Changed | Mean edit-content F1 |
| --- | ---: | ---: | ---: |
| V2 forced | 5/20 | 20/20 | 0.5601 |
| V15 open span | 5/20 | 19/20 | 0.5347 |
| V15 with V2 fallback | 5/20 | 20/20 | 0.5680 |

For V15 with fallback, 5 rows exactly match the silver article (8, 11, 14,
17, 20). Five more preserve the intended fact despite different wording or
punctuation (4, 5, 12, 15, 18). Thus a *provisional* silver-target semantic
reading is 10/20. This number is not a validated accuracy estimate: it is a
single reviewer's interpretation on selected development rows, and some
silver targets and citations are themselves imperfect. In particular, a
transfer table may establish a destination club without proving a timeless
present-tense claim. The remaining ten rows do not complete the intended
revision. Exact match alone understates meaning-preserving edits, while
changed-count and lexical overlap alone overstate them.

## Row-level classification

| # | Article ID | Outcome relative to silver target | Specific observation |
| ---: | ---: | --- | --- |
| 1 | 7828837 | Partial | Adds “assistant coach” but omits BSC Glasgow and leaves the retired playing role in the main clause. |
| 2 | 30245101 | Different edit | Changes the second sentence's company type; the target changes “organisation” in the first. The silver phrase “an centralized unit” is ungrammatical. |
| 3 | 1078723 | Wrong span | Rewrites the colostomy definition rather than replacing “stoma appliance”; duplicates the meaning of “that creates one”. |
| 4 | 49913512 | Semantic target complete | Substitutes Al-Tai for Al-Ahli and removes the old league qualifier. The destination club appears in the transfer table. |
| 5 | 53665488 | Semantic target complete | Mechelen–Brussels differs from silver Mechelen-Brussels by dash style. |
| 6 | 27276873 | Wrong edit | Adds the MP's name instead of changing British to Welsh. The cited evidence does not establish Welsh nationality. |
| 7 | 2898694 | Wrong relation | Adds *A Midnight Clear* as a second novel rather than making the small “by” to “of” target edit; the cited evidence describes it as third. |
| 8 | 36222194 | Exact | Changes the basketball club and league. |
| 9 | 52531888 | Partial after fallback | Qwen's old span fails exact matching; V2 fallback outputs only “Renewal–” and omits the full party name. |
| 10 | 31276607 | Partial | Changes Nashville MLS to Nashville SC but retains “expansion” and omits the requested Major League Soccer relation. |
| 11 | 49625783 | Exact | Changes both instances of the city-name diacritic; this is orthographic. |
| 12 | 57877408 | Semantic target complete | “Australian based club Frankston Pines” conveys the target “Australian club Frankston Pines” and mirrors the evidence wording. |
| 13 | 54877092 | Different edit | Replaces flyweight with bantamweight from a ranking row, missing the 2017 WBC-title claim and mixing time contexts. |
| 14 | 3390200 | Exact | Premier League to First League. |
| 15 | 37889509 | Semantic target complete | Changes the club to Energie Cottbus while retaining the centre-back role; the gold reorders the same clause. |
| 16 | 30439348 | Temporal error | Replaces current Kisvárda with PAS Giannina from 2013–15 rows; the target only adds the professional/midfielder/Hungarian descriptors. |
| 17 | 37994617 | Exact | Patriots to Dolphins. |
| 18 | 4098790 | Semantic target complete | Changes Rapid București to Politehnica Iași. “Manager” in the output aligns with a cited staff table; the gold says “head coach”. |
| 19 | 15184203 | Contradictory update | Keeps Middlesbrough as the main current club and appends “now Birmingham City” parenthetically. |
| 20 | 43996224 | Exact | Budaörsi SC to Újpest. |

## Why V15 does not solve the problem

1. **The supervision and inference tasks differ.** V13 QLoRA was trained to
   choose and fill one supplied candidate. V15 asks an untrained Qwen3-14B to
   choose sentence, exact old span, new span, and citations jointly. The
   previous 100-step V13 pilot exposed about 400 of 45,319 prepared examples
   (0.88% of an epoch); it was not substantial Qwen fine-tuning.
2. **The target fact is underspecified by noisy evidence.** Rows 2, 6, and 13
   show that a plausible local change can miss the intended update. Rows 16
   and 19 show historical-row selection and a nonreplacement that leaves an
   old current claim intact.
3. **Generation and location must be measured separately.** V2's first
   candidate could form the exact silver article for 7/20 rows; its first two
   could do so for 11/20. V15 can escape this exact location ceiling, but it
   also adds a much harder free-form location decision. The present 5/20
   exact result shows no exact gain on the inspected slice.
4. **Silver supervision is noisy.** The gold article in row 2 is ungrammatical;
   row 6's cited evidence does not establish the changed nationality. More
   examples alone cannot resolve such cases without evidence-quality labels.

## Next model: evidence-bound edit planner plus span renderer

Training target for each *article, evidence, edit* example:

`(sentence_id, evidence_row_id, relation, old_value, new_value, start, end, action)`

The action is `REPLACE`, `INSERT`, or `KEEP`. A renderer copies all untouched
source characters. The model should select a subject and relation from the
evidence row's column headers, then predict a time-qualified new value.
Historical rows from the same entity are explicit negative examples. A
separate replacement generator is used only after the planner chooses a
supported edit. The generator receives the chosen source sentence and bound
evidence row, not a bundle of weakly related rows.

This is a design decision motivated by the V15 failures, not a tested V16
result. The FRUIT paper's EDIT5 copy-oriented representation and FELIX's
tagging/insertion decomposition support reducing free-form generation; RARR
supports evidence-attributed revision with source preservation. A recent
FRUIT study reports that table-structured evidence often helps and warns
about data leakage in zero-shot LLM evaluations.

## Training and evaluation sequence

1. Build article-disjoint train/dev splits. Use the existing 36,507 V10 edit
   pool as the starting corpus, but keep only examples with a reconstructable
   old/new span and a specifically supporting evidence row. Record dropped
   rows and source hashes. Do not label an uncited row negative merely because
   its words differ; use verified temporal or subject/relation mismatches.
2. First train the structured planner with positives, same-article distractor
   rows, and wrong historical rows. Evaluate row selection, sentence selection,
   span recall, and joint edit-plan accuracy separately before generation.
3. Train an 8B-class or encoder-decoder edit generator on the same evidence
   format seen at inference. A short pilot should contain enough optimizer
   steps to cover the selected dataset at least once; compare checkpoints on
   a disjoint development set. Do not infer progress from falling training
   loss alone.
4. Compare V2, V15, planner-only oracle rendering, planner + trained
   generator, and the same generator with gold evidence. Reuse exactly the
   same inputs and evaluation rubric. Freeze prompts and decisions before
   measuring a new held-out set; report confidence intervals for manual
   semantic and support judgments.
5. Manual review must mark: intended fact updated, old contradiction removed,
   new claim supported by cited row, unrelated facts preserved, and temporal
   consistency. Report these separately from silver exact and edit-content
   F1. Include numeric, table, text, and current-vs-historical slices.

## Sources

- Logan IV et al., FRUIT, NAACL 2022: <https://aclanthology.org/2022.naacl-main.269/>
- Mallinson et al., FELIX, EMNLP 2020: <https://aclanthology.org/2020.findings-emnlp.111/>
- Gao et al., RARR, ACL 2023: <https://aclanthology.org/2023.acl-long.910/>
- Datta et al., FRUIT empirical study, GEM 2026: <https://aclanthology.org/2026.gem-main.28/>
