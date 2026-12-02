# V39 confirmation and semantic generation architecture

Date: 2026-11-30. This is a design review, not a new model result. The input
archive is `v39_safe_multiloc_261_300_review.tgz`, SHA-256
`99e0ceaa2270407a2932309a94d3c5229af02b1706677a923e2b5f3424d4b8f1`.
The local V2 development data, frozen split, V2 predictions, V39 source files,
and separately supplied V26 prediction file match their archived hashes. The
V26 protocol and DataHub checkpoint files were not locally available for an
independent hash check.

## What V39 actually established

The prespecified rows 261–300 yield 16/40 baseline and 16/40 selected silver
full-article exact, 0 paired gains, 0 paired losses, and 3 switches. Mean
edit-content F1 falls from 0.57445 to 0.56556. The posthoc candidate union is
20/40. The selector's earlier gains on rows 231–260 were development results;
the independent V39 confirmation does not replicate them. Do not promote the
V39 policy.

The four exact candidates left unselected are qualitatively different:

| Frozen row | Exact alternative | Interpretation |
| --- | --- | --- |
| 270 | Drops `F.C.` from `Hapoel Tel Aviv F.C.` | Mostly a naming convention. The saved baseline already expresses the new club. |
| 275 | Uses `Thero` instead of `Thera` | Orthographic/title variant. The saved baseline already identifies the successor. |
| 278 | Replaces `Populist Party` with `American Independent Party` | Source evidence includes both party-related entries. Silver string identity alone cannot decide the best evidence-grounded statement. The saved baseline wrongly inserts a party phrase without removing the old one. |
| 283 | Replaces `southeast of Honshu` with `southeast of Tokyo` | The cited table gives Tokyo as prefecture, not a direct southeast-of-Tokyo relation. Exact silver wording is not itself proof of entailment. |

The three selected switches also expose the semantic bottleneck. Row 264
retains `currently plays in Erovnuli Liga 2` despite a newer first-division
team table. Row 283 changes `Izu archipelago` to `Izu Islands` but leaves the
old geographic qualifier. Row 288 edits a society's location in the first
sentence while the target edit is a member's name in a later sentence. Thus a
larger pool plus token likelihood and surface gates can select grammatical,
high-probability, irrelevant revisions. The four-union gap does not imply four
new correct factual updates are immediately available.

Earlier paired evidence agrees: V26 achieved 71/300 silver exact with its
selected edit versus 113/300 at a silver location; top-eight exact-splice
reachability was 200/300. V31 raised the first-100 posthoc union from 27 to
44, but a likelihood rule selected 31 and lost 3 baseline hits. V27's
synthetic-negative fusion ranker selected 4/30 versus 9/30 for Qwen. V29b's
fine-tuned T5Gemma added 0 beyond the V28 Qwen candidate union on its first
30. V35 zero-shot 30B had 0 predicted-location gains and 1 loss on the hard
30. V36c's short transfer-specific adaptation showed some obsolete-relation
removal but no predicted exact gain in its eight transfer examples and unsafe
changes elsewhere. These experiments rule out **automatic** benefit from
adding a decoder, more candidates, or another surface selector; they do not
rule out an architecture designed for different semantic errors.

## Literature tied to failure type

| Failure type here | Primary result | Design implication and limit |
| --- | --- | --- |
| Evidence changes a relation; old relation remains | [FRUIT](https://aclanthology.org/2022.naacl-main.269/) explicitly requires replacing obsolete facts while preserving text and attributes errors to numbers, evidence distortion, and missing/contradictory updates. [Evidence-based Factual Error Correction](https://aclanthology.org/2021.acl-long.256/) separates targeted correction from merely producing some supported fact. | Train on old claim, new evidence, and the *relation to remove*, then check the complete resulting sentence. FRUIT's silver evidence is incomplete and exact match is not a support label. |
| Entity and table column confusion | [FactEditor](https://aclanthology.org/2020.acl-main.17/) edits text with structured facts. [LoFT](https://aclanthology.org/2023.eacl-main.40/) uses table logic forms for planning and verification. [ToTTo](https://aclanthology.org/2020.emnlp-main.89/) conditions one-sentence generation on highlighted cells. | An entity–column–value plan is more relevant than a bare evidence string. FRUIT tables are noisier than these source tasks, so alignment and explicit uncertainty are essential. |
| Topically relevant evidence supports the wrong relation or time | [Claim-conditioned support ranking](https://aclanthology.org/2026.akbc-1.7/) shows relevance rankers miss direction/negation. [Zero-shot Faithful Factual Error Correction](https://aclanthology.org/2023.acl-long.311/) asks questions and checks answers in evidence. | Verify subject, predicate, object, direction, time and whether an old clause remains. A generic similarity score is inadequate. |
| Fluency score beats correct edit | [Retrieve-Edit-Rerank](https://aclanthology.org/2020.acl-main.228/) and [contrast candidate generation/selection](https://aclanthology.org/2021.naacl-main.475/) motivate choosing complete edited outputs rather than locations alone. [Dependency-level entailment](https://aclanthology.org/2020.findings-emnlp.322/) localizes unsupported relations. | A task-specific comparator must see old sentence, evidence, proposed sentence and old-vs-new factual change; train on *real generated* errors and include KEEP. Prior V27 synthetic negatives did not transfer. |
| Uncontrolled rewriting or missed edit location | FRUIT's **EDIT5** uses copy/reference tokens; the separate [EdiT5](https://aclanthology.org/2022.findings-emnlp.156/) uses tag/reorder/insert. [RARR](https://aclanthology.org/2023.acl-long.910/) post-edits while preserving the source. | Keep deterministic article splicing; reserve generative capacity for revised sentence. This alone does not determine which sentence or relation to change. Prior V8 already piloted a limited FLAN-T5-XL EDIT5 target, so repeating it without a new mechanism is low priority. |
| FRUIT-specific evaluation risk | The [2026 FRUIT empirical study](https://aclanthology.org/2026.gem-main.28/) finds table evidence useful, but generic self-reflection and evidence reordering do not reliably improve its reported measures; it flags leakage and metric limitations. | This supports typed evidence handling and a fixed, separated evaluation. Its UpdateROUGE/entity metrics cannot be compared numerically with this project's silver full exact. |

## Proposed architecture: relation-aware edit experts

1. **Evidence and old-claim parser.** From the proposed old sentence and two
   candidate evidence items, extract typed fields:
   `subject, predicate, old_object, new_object, valid_time, polarity,
   evidence_id, support_status`. Keep table row/column boundaries. The parser
   may return `uncertain`; it must not fabricate a missing league or loan
   status. A plan is a short supervised record or constrained choice, not an
   unconstrained JSON article. The V6 free-plan failure is relevant here.
2. **Two conditional generators, initially sharing the existing Qwen3-14B
   checkpoint.** A field/cell branch copies aligned names, numbers and dates
   then generates grammar around them. A prose branch generates a whole
   replacement sentence from old sentence, evidence and a short relation
   plan. Each must explicitly remove any old *current* relation contradicted
   by newer evidence, while retaining dated historical statements unless
   evidence refutes them. Use separate lightweight adapters only if the
   train-only pilot demonstrates specialization. This is a proposal derived
   from the cited architectures, not a published FRUIT score.
3. **Candidate comparison at the semantic edit level.** For each branch's
   complete spliced output and the saved baseline, evaluate: new claim
   supported, obsolete current claim removed, unrelated old claims preserved,
   citation and table column correct, plus an uncertainty/KEEP option. Train
   on actual training-article model outputs with article-disjoint calibration;
   random word swaps are insufficient. A relation verifier is a supporting
   model; Qwen remains the generative editor.
4. **Optional third generator only after complementarity is measured.** A
   separately task-trained encoder–decoder with edit/copy supervision could
   cover cases where Qwen fails on multi-clause realization. Repeating V29b
   T5Gemma's same-span objective or testing a larger zero-shot model is not a
   strong next experiment. [FineEdit](https://aclanthology.org/2025.findings-emnlp.118/)
   is an instruction-editing candidate, but its published benchmark does not
   test FRUIT evidence relations; require an equal-input union test before
   training or fusion.

## Shortest credible test

* **CPU first:** on article-disjoint training data, manually label 60–100
  sampled old/evidence/revision triples across transfers, positions, dates,
  numbers, names, and prose. Record `new_fact_supported`,
  `old_current_fact_removed`, `unrelated_change`, and `evidence_ambiguous`.
  Measure how often a typed plan can be extracted without looking at a gold
  target at inference. This prevents another 3-hour run on unreliable labels.
* **Small paired generation pilot:** keep the same locations, cited evidence,
  Qwen14 weights and decoding budget. Generate baseline and plan-conditioned
  sentences for 30–50 **training-held** articles. Report *human-adjudicated*
  supported complete gains/losses, silver exact, candidate union, and cost.
  The saved baseline remains a candidate. Do not treat a plan derived from the
  silver target as an inference result.
* **Only with complementary supported candidates:** generate real train-only
  negative outputs, train the semantic comparator with hard KEEP examples,
  and test once on a disjoint train-held slice. The 300 frozen development
  articles are already heavily inspected. Freeze the model and thresholds
  before using the 682 reserved articles for a final, one-time test. The
  official FRUIT human-supported gold set, if available and disjoint, is a
  separate valuable evaluation, not a source of training targets.

**Decision threshold:** a bigger candidate union alone does not justify
training a fusion model. Require at least several *semantically complete,
evidence-supported* new candidates without comparable losses in the paired
training-held pilot; then require the trained selector to realize a positive
paired gain on untouched data. Any numerical target here is a stop/go rule,
not a predicted improvement.
