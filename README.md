# RevProof: Evidence-Grounded Document Revision

**Research prototype · FRUIT-WIKI · large generative editing models**

RevProof studies the transition from an outdated article Aₜ to a revised article Aₜ₊₁, conditioned on newer evidence E. A successful editor must add supported information, remove or qualify superseded claims, and preserve unrelated content. This is harder than producing a plausible sentence about the same topic: subject, relation, direction, time, and evidence citation must agree.

The project has progressed from constrained span replacement to a **Qwen3-14B edit-program generator**. The current V42 experiment trains a 4-bit LoRA adapter on the publisher's FRUIT training shards. A deterministic renderer reconstructs the article from generated copy markers, citations, and new sentences. An earlier local Qwen editor and a typed-table candidate generator remain separate experimental experts. Their conservative late-fusion policy **has not demonstrated a gold-test gain**.

> **Result status, 1 December 2026.** V42 training is in progress. The latest reviewed checkpoint is step 3000 on **50 silver development articles**: UpdateROUGE-1/2/Lsum = **40.75 / 31.86 / 38.60**, with **3/50** full-article exact matches. No V42 score on the publisher's **914-example human-verified gold set** is available yet. The development numbers below must not be compared numerically with published gold results.

## Research questions

1. **Where is the obsolete claim?** Evidence selection, sentence selection, and span boundaries can fail independently of generation.
2. **What changed?** A new club can invalidate an old loan or league clause. A historical table row does not establish a present-tense relation.
3. **How much should be rewritten?** A short-span editor preserves surrounding text exactly but cannot express every insertion, deletion, or multi-sentence update. A full-edit generator has broader coverage and more opportunity to add unsupported content.
4. **When does another model help?** A larger candidate set matters only if it contains complementary supported revisions and a selector chooses them without discarding correct baseline outputs.

## Model architecture

The solid path is the implemented **V42 full-edit generator**. Dashed paths are implemented candidate experts under investigation; their existence does not imply a measured fusion improvement.

```mermaid
flowchart TB
    A[Old article: indexed sentences] --> P[Publisher input with numbered evidence]
    E[New evidence: prose and tables] --> P
    subgraph F[Primary full-edit generator - V42]
      P --> T[Qwen3-14B and 4-bit NF4 LoRA]
      T --> S[Edit program: copy markers, citations, new sentences]
      S --> V[Validate copy order, reference IDs, reconstruction]
      V --> R[Deterministic article reconstruction]
    end
    subgraph L[Local-edit expert - V21/V26]
      P -.-> SE[Sentence and evidence selector]
      SE --> QA[QA span locator: sentence, start, end, evidence]
      QA --> G[Qwen3-14B replacement-phrase generator]
      G --> SP[Splice phrase; copy all other characters]
    end
    subgraph B[Typed-table candidate - V40/V42]
      P -.-> AL[Conservative row and column alignment]
      AL --> TC[Entity and value copy candidate]
    end
    R --> C{Fixed late-fusion policy}
    SP -.-> C
    TC -.-> C
    C --> O[Revised article]
    O --> M[Exact match, UpdateROUGE, human evidence review]
```

The primary output representation is compact: `[n]` copies old sentence n; `(m)` cites evidence item m; other emitted text is a new sentence. The [validator](span_editor/full_edit_v42.py) rejects invalid copy order, out-of-range references, prompt leakage, and failed reconstruction. These are **format checks, not semantic entailment**. Invalid or overlength generations fall back to copying the source. [Gold inference](span_editor/evaluate_gold_v42.py) reads an input-only file; the [scorer](span_editor/score_gold_v42.py) opens labels only after predictions are complete.

The [local expert](span_editor/local_expert_v42.py) scores sentence/evidence pairs, proposes character windows, generates a replacement phrase, and copies every character outside the chosen window. The table branch emits a candidate only after conservative entity/row/column alignment. The [implemented fusion policy](span_editor/fuse_experts_v42.py) retains a structurally valid full-edit output and considers table or local candidates when it is invalid. A learned semantic comparator is a **research direction**, not a completed component.

### Training and inference contract

| Property | V42 implementation |
| --- | --- |
| Generator | Qwen/Qwen3-14B, quantized to 4-bit NF4 |
| Adaptation | LoRA rank 16, alpha 32, dropout 0.05 on q/k/v/o projection modules |
| Supervision | Publisher edit-program targets; unchanged sentences use copy tokens |
| Training data | Official FRUIT train shards 0–7; indices checked in code |
| Planned budget | Up to 60,000 selected examples, 12,000 optimizer steps, effective batch size 4 |
| Recovery | Optimizer checkpoint every 100 steps; resume from latest complete checkpoint |
| Gold inference | Greedy decoding, 1536-token input limit, 384-token output limit, per-row resumable outputs |
| Gold fusion | Fixed invalid-only policy; no label-dependent candidate selection |

The implementation is in [training](span_editor/train_full_edit_v42.py), [data preparation](span_editor/prepare_gold_v42.py), [generation](span_editor/evaluate_gold_v42.py), and [scoring](span_editor/score_gold_v42.py). The [V42 design record](research/v41_to_v42_full_edit_gold_benchmark.md) documents the transition and benchmark contract.

## Data and evaluation protocol

FRUIT-WIKI pairs Wikipedia snapshots with later evidence. Its large training set is **distantly supervised**; the original work also released a **914-instance human-verified gold evaluation set**. We identify the cohort and evidence condition with every number because the earlier short-span screens, frozen development slice, and official gold set answer different questions.

| Partition or cohort | Role | Interpretation |
| --- | --- | --- |
| Official train shards 0–7 | V42 generator training | Silver labels; no gold-test targets |
| Official train shard 8 | Reserved train-held candidate work | Excluded from V42 generator fitting |
| Official train shard 9 | V42 checkpoint development | Current fixed first 50 articles; silver and repeatedly inspected |
| Local V2 development, 1,082 article IDs | Historical local-editor analysis | 100 previously inspected, 300 hash-frozen validation, 682 reserved in the [split manifest](research/v25_frozen_development_split.json) |
| Official gold_test, 914 examples | Final publisher benchmark | Human-verified support; V42 result pending |

**Metrics have different meanings.** Full-article exact match compares the normalized complete prediction with one reference. It is strict about spelling and formatting; exact silver text does not prove that every clause is supported. Edit-content F1 and replacement LCS F1 are local overlap diagnostics, not publisher gold metrics. **UpdateROUGE-1/2/Lsum** scores newly added sentence text relative to the old article, following the released [FRUIT metric](https://github.com/google-research/language/blob/master/language/fruit/metrics.py) and [addition extractor](https://github.com/google-research/language/blob/master/language/fruit/rendering_utils.py). The [V42 scorer](span_editor/score_gold_v42.py) implements that extraction and bootstrap aggregation.

An **oracle location** supplies a silver position/citation; a **candidate union** chooses a candidate after seeing the reference. Both are diagnostic upper bounds, never selected accuracy. **Reachability** means a proposed location can reconstruct the silver edit, not that a generated claim is supported. Evidence support requires separate inspection of subject, relation, direction, time, obsolete-claim removal, and unrelated changes.

## Experimental record

The following are **within-cohort comparisons**. An inspected 100-article short-span result cannot be read as a score on all Wikipedia updates or on the official gold set.

| Study | Fixed cohort | Observation | Interpretation |
| --- | --- | --- | --- |
| V1 → V2 | Next 100 silver short-span articles | V1 **9/100**; V2 forced **20/100**; V2 gated **17/100** exact | Better localization and generation on a filtered span task; [paired analysis](results/span_v2_frozen_dev/ANALYSIS.md) |
| V21 / V26 | Hash-frozen 300 silver development articles | Trained Qwen14 selected edit **71/300** exact; silver location/citation **113/300** | A location-to-generation gap remains; [protocol](research/v26_frozen_generator_protocol.md) |
| V27 fusion | First 30 frozen development articles | Qwen **9/30**; synthetic-negative ranker **4/30**; union **9/30** | Five correct Qwen outputs were replaced; [audit](research/v27_seen30_failure_analysis.md) |
| V28 → V31 | First 100 frozen articles, already inspected | Single Qwen edit **27/100**; V28 union **36/100**; V31 union **44/100** | Extra locations add *posthoc* candidates, not selected accuracy; [audit](research/v31_failure_bundle_analysis.md) |
| V29b trained T5Gemma | First 30 frozen articles | **0** exact edits added beyond V28 Qwen union | No demonstrated complementarity in this pilot; [protocol](research/v29_t5gemma_pilot.md) |
| V35 zero-shot 30B | Frozen difficult rows 101–130 | At saved predicted positions, trained 14B **3/30**, 30B **2/30** | Larger unadapted model did not beat task-trained 14B; [review](research/v35_review_and_v36_decision.md) |
| V36c relation-focused training | Same difficult 30 | Predicted-location exact **3/30 → 2/30**; some stale loan clauses removed | Partial semantic gains with unrelated regressions; [review](research/v36c_hard30_decision.md) |
| V37 evidence plan | Frozen rows 131–230 | Baseline **19/100 → 19/100**, zero switches | Conservative rule abstained throughout; [review](research/v37_review_and_v38_decision.md) |
| V38 then V39 | Rows 231–260; independent rows 261–300 | V38 **6/30 → 8/30**; V39 confirmation **16/40 → 16/40** | Initial selector gain did not replicate; V39 union **20/40** is posthoc; [review](research/v39_semantic_generation_architecture.md) |
| V40 two-branch collection | 30 training articles | Qwen baseline **15/30**, union **15/30** | No incremental exact candidate; not a generalization estimate; [review](research/v40_pilot30_decision.md) |
| V41 real-draft repair | Disjoint held training 100; difficult development 30 | Held **37/100 → 36/100**; difficult **3/30 → 3/30** | Repair did not improve paired exact; [decision](research/v41_to_v42_full_edit_gold_benchmark.md) |

The bottleneck is not only candidate availability. In the V37 100-article audit, **47 of 81 nonexact baseline revisions** had both the silver sentence and citation selected. The generator could still omit a qualifier, keep a superseded loan, invert a table relation, or write a topically relevant but different fact. See the [row-level review](research/v37_review_and_v38_decision.md).

### V42 checkpoint study on official training-shard development

![V42 UpdateROUGE on the same 50 silver development articles](docs/figures/v42_dev50_update_rouge.svg)

The **1024 → 1536 token** comparison holds step 1500 fixed: 11 previously overlength inputs become valid, and UpdateROUGE-Lsum rises **27.58 → 35.04** without an exact-match gain. The **1500 → 3000 step** comparison holds 1536 tokens and the same 50 articles fixed: exact rises **2/50 → 3/50**, one gain and zero losses; 31 outputs change. The added exact case mainly corrects a prize name and removes a duplicate. More meaningful partial progress appears in a player-transfer case: step 3000 removes an obsolete loan clause that step 1500 retained. Yet a historical league row still becomes a false present-tense claim, and another case adds a medal assertion not supported by the displayed evidence. These are **silver dev probes**, not gold results. See the [context audit](research/v42_context1500_paired_audit.md) and [paired checkpoint audit](research/v42_step1500_vs3000_audit.md).

## Public benchmark context

The original [FRUIT paper](https://aclanthology.org/2022.naacl-main.269/) reports EDIT5-3B at **47.4 / 34.0 / 41.1** UpdateROUGE-1/2/L on its gold evaluation set. A later [FRUIT empirical study](https://aclanthology.org/2026.gem-main.28/) reports Llama-3-8B with QLoRA at **44.8 / 32.9 / 39.5**. These are published reference results, **not RevProof results**. We will compare only after freezing the V42 checkpoint, input budget, and fusion policy and scoring all 914 official gold examples. The current 50-article development chart must not be placed in the same leaderboard.

## Failure analysis and next hypotheses

| Failure mode | Representative finding | Mechanism under study |
| --- | --- | --- |
| Obsolete relation survives | New club but old loan or league relation remains | Explicit old-claim/new-claim plan and full-sentence contradiction check |
| Table relation or time is misread | Past top-division appearance becomes current membership | Header/row/column alignment plus temporal scope; abstain if ambiguous |
| Correct topic, wrong update | An extra supported fact is added while target correction is missed | Compare proposed edit against the old claim, not only the evidence topic |
| Silver target conflicts with available evidence | Club or role differs from cited row | Report silver match and independent support judgment separately |
| More candidates cause losses | V27 ranker and V38/V39 switches replace correct outputs | Train selection on *real generated* train-only errors with a KEEP option |

The strongest architectural hypothesis is a **relation-aware generator and verifier** that jointly represents subject, predicate, old value, new value, time, and evidence ID while retaining full-edit generation for multi-sentence changes. That verifier has **not** been trained or validated. This repository records successful and failed pilots rather than promoting candidate-oracle upper bounds as system scores. The [architecture review](research/v39_semantic_generation_architecture.md) connects these errors to FRUIT, factual correction, table-grounded generation, and retrieve-edit-rerank literature.

## Repository guide

| Path | Role |
| --- | --- |
| [`span_editor/`](span_editor/) | Versioned selectors, locators, generators, validators, and evaluators |
| [`span_editor/full_edit_v42.py`](span_editor/full_edit_v42.py) | V42 edit-program format and validation |
| [`span_editor/train_full_edit_v42.py`](span_editor/train_full_edit_v42.py) | Official-shard QLoRA training and checkpoint protocol |
| [`span_editor/evaluate_gold_v42.py`](span_editor/evaluate_gold_v42.py) | Input-only, resumable 914-example inference |
| [`span_editor/score_gold_v42.py`](span_editor/score_gold_v42.py) | UpdateROUGE and separate exact-match diagnostics |
| [`span_editor/local_expert_v42.py`](span_editor/local_expert_v42.py), [`span_editor/fuse_experts_v42.py`](span_editor/fuse_experts_v42.py) | Optional candidate collection and fixed late fusion |
| [`research/`](research/) | Protocols, held-out audits, version decisions, and negative results |
| [`results/`](results/) | Small archived diagnostics; weights and raw FRUIT data are excluded |
| [`tools/`](tools/) | DataHub experiment orchestration and figure generation |
| [`tests/`](tests/) | Regression tests for the editors, evaluators, and experiment stages |
| [`experiments/`](experiments/) | Earlier baseline and pilot entry points, retained for reproducibility |
| [`docs/runbooks/`](docs/runbooks/) | Historical DataHub and Colab runbooks |

Raw FRUIT data, model weights, and runtime checkpoints are deliberately not committed. The [research index](research/README.md) and [results index](results/README.md) link to underlying decisions and archived analyses. This is a research repository, not a production fact-checking system.

## Research references

- Logan IV et al., [*FRUIT: Faithfully Reflecting Updated Information in Text*](https://aclanthology.org/2022.naacl-main.269/), NAACL 2022. Task, dataset, edit-program format, and human-verified gold set.
- Datta et al., [*Evaluating the Reliability of LLMs in Faithfully Updating Text*](https://aclanthology.org/2026.gem-main.28/), GEM 2026. FRUIT-specific LLM comparisons and evidence-structure analysis.
- Publisher [FRUIT code and data format](https://github.com/google-research/language/tree/master/language/fruit) and [UpdateROUGE implementation](https://github.com/google-research/language/blob/master/language/fruit/metrics.py).
- Further architecture sources and their limits are discussed in the [semantic architecture review](research/v39_semantic_generation_architecture.md) and [V36 literature memo](research/v36_architecture_literature.md).
