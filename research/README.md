# Research index

## Current program: large generative FRUIT editors

| Stage | Record | Evidence |
| --- | --- | --- |
| Official full-edit objective | [V41 → V42 architecture and gold protocol](v41_to_v42_full_edit_gold_benchmark.md) | Qwen3-14B edit-program generator on official train shards 0–7; official 914-example gold result pending |
| Checkpoint context ablation | [V42 1024 vs 1536 audit](v42_context1500_paired_audit.md) | Same step 1500 and 50 silver dev articles; 11 overlength inputs recovered |
| Checkpoint training progress | [V42 step 1500 vs 3000 audit](v42_step1500_vs3000_audit.md) | Same 1536-token input and 50 silver dev articles; UpdateROUGE-Lsum 35.04 → 38.60; exact 2 → 3 |
| Semantic architecture | [V39 evidence and relation review](v39_semantic_generation_architecture.md) | Current errors, literature, and proposed relation-aware generator/verifier |
| Frozen split | [V25 split manifest](v25_frozen_development_split.json), [V26 protocol](v26_frozen_generator_protocol.md) | 100 inspected, 300 validation, 682 reserved local development IDs |

The [root README](../README.md) gives a cohort-specific research summary and architecture diagram. V42's development results are not comparable to published gold scores.

## Local-edit experiment history

- [V27 fusion failure](v27_seen30_failure_analysis.md): synthetic negatives caused five paired losses on the first 30 frozen articles.
- [V31 candidate audit](v31_failure_bundle_analysis.md): 44/100 posthoc union versus 27/100 selected baseline on inspected IDs.
- [V35 larger-model pilot](v35_review_and_v36_decision.md): zero-shot 30B did not beat the trained 14B on predicted locations.
- [V36c relation transfer pilot](v36c_hard30_decision.md): some stale relations removed, but no net exact gain.
- [V37 to V38 decision](v37_review_and_v38_decision.md) and [V38 to V39 decision](v38_review_and_v39_decision.md): evidence-plan abstention and multi-location selection.
- [V39 confirmation](v39_semantic_generation_architecture.md): no exact gain on independent frozen rows 261–300.
- [V40 candidate-collection decision](v40_pilot30_decision.md): no incremental exact candidates in the first 30 training articles.
- [V41 real-draft repair](v41_real_draft_repair.md): held and frozen paired results did not justify promoting the repair adapter.

## Earlier span-editor direction

- [DataHub sentence-editor v4 runbook](datahub_sentence_editor_v4.md):
  broader single-sentence training data, cross-fitted evidence selection,
  `KEEP`/`EDIT` generator, evidence checks and a paired evaluation on the
  previously frozen untouched 100 development IDs. No v4 result exists yet.
- [DataHub span-editor runbook](datahub_span_editor.md): strict short-span
  FRUIT subset, trained locator, FLAN-T5-XL infiller, copy-constrained
  reconstruction, and a fresh development slice.
- [Span-editor v1 result analysis](../results/span_v1_fresh_dev/ANALYSIS.md):
  31/100 gold-span and 15/100 end-to-end exact on a fixed silver development
  slice, with per-example error analysis and limits.
- [Span-editor v2 literature decision](span_editor_v2_literature_decision.md):
  evidence-reference supervision, larger FRUIT training coverage, candidate
  boundaries, and paired evaluation without gold-location leakage.
- [DataHub span-editor v2 runbook](datahub_span_v2.md): complete download,
  conversion, three-component training, frozen paired evaluation and audit.
- [Span-editor v2 paired result analysis](../results/span_v2_frozen_dev/ANALYSIS.md):
  v1 9/100, v2 forced 20/100 and v2 gated 17/100 on the same newly inspected
  FRUIT silver development IDs; breakdown of remaining failures.
- [DataHub span-editor v3 runbook](datahub_span_v3.md): train a complete-span
  boundary ranker, screen candidate recall on inspected examples, and pair
  v2/v3 on a new frozen development slice. The first v3 screen missed its
  gate: 56/100 exact spans versus v2's 65/100.
- [Hard-negative boundary follow-up](datahub_span_v3_hard.md): the unranked
  v3 pool contained 77/100 gold spans, so mine training-set selector/QA
  mistakes and test whether a new ranker can keep them in the first eight.
  The [seen-row result](../results/span_v3_seen_probe/ANALYSIS.md) was
  57/100, below v2's 65/100 and the hybrid's 69/100; this branch is closed.
- [Local-editor case analysis](fruit_local_gate500_analysis.md): the completed
  500-step oracle-locus experiment and provisional human review that motivate
  the new target.
- [One-window experiment decision](local_edit_next_step.md): pretraining
  rationale and structural-filter feasibility. Its stages predate the new
  implementation; use the span-editor runbook for current commands.

## Completed pilot records

| Topic | Record |
| --- | --- |
| FRUIT one-sentence positive control | [fruit_local_control120_analysis.md](fruit_local_control120_analysis.md) |
| FRUIT full-article generator | [fruit_xl_gate500_analysis.md](fruit_xl_gate500_analysis.md) |
| FRUIT data and initial gate | [fruit_editor_runbook.md](fruit_editor_runbook.md), [datahub_fruit_gate.md](datahub_fruit_gate.md), [datahub_fruit_local.md](datahub_fruit_local.md) |
| Code change silver pretraining | [codoc_300_analysis.md](codoc_300_analysis.md), [codoc_training_runbook.md](codoc_training_runbook.md) |
| Earlier sparse/oracle experiments | [architecture_decision.md](architecture_decision.md), [evidence_grounded_revision_reset.md](evidence_grounded_revision_reset.md) |
| Dataset survey | [dataset_sources.md](dataset_sources.md) |

The [previous root README](README_legacy_2026-11-07.md) is archived for
historical commands and context. Its status section is superseded by the
current root README and the experiment records above.
