# RevProof: Evidence-Grounded Article Revision

**FRUIT-WIKI · structured editing · Qwen3-14B · exact-copy rendering**

RevProof studies how to revise an outdated article using newly cited evidence. The editor must identify the stale claim, express the supported replacement, remove incompatible old relations, and preserve unrelated text. A transfer from a loan at one club to a permanent contract at another, for example, requires changing both the club and the employment relation.

The project investigates two complementary generation units: a **bounded local replacement** that copies every other character, and a **cited article-edit program** that can copy, omit, and generate whole sentences. Both use a quantized Qwen3-14B backbone with task-specific LoRA adapters. Evidence binding, table-cell alignment, validity checks, and candidate selection are studied as separate decisions.

## Results at a glance

Each row below identifies its own cohort and evaluation condition. UpdateROUGE scores **added text**, rather than the copied body of the article.

| System or evaluation | Data and condition | Full-article exact | UpdateROUGE-1 / 2 / Lsum |
| --- | --- | ---: | ---: |
| V26 local editor | Fixed 300-article silver development cohort; predicted address and evidence | **71/300 (23.7%)** | **75.53 / 67.42 / 73.91** |
| Final-presentation fusion evaluation | Same 300 articles; author-reported final review | **113/300 (37.7%)** | Not reported for this output |
| V26 with reference address | Same 300 articles; target-informed location diagnostic | **113/300 (37.7%)** | 87.25 / 83.01 / 86.85 |
| V26 DataHub silver evaluation | Separate 914-item silver subset | Not reported | **43.71 / 31.65 / 39.30** |
| V42 full-program editor, step 5,900 | Separate 200-article silver development sample from official training shard 9 | **8/200 (4.0%)** | 41.22 / 31.61 / 37.30 |

The final presentation also reports **219/300 author-reviewed similar matches (73.0%)** for the fusion output. This is a review category, distinct from exact match and UpdateROUGE. The two 113/300 rows above have different inputs: the reference-address experiment supplies target-derived location information, while the reported fusion evaluation does not use that diagnostic condition.

**Provenance.** The V26 300-article scores are documented in the [frozen protocol](research/v26_frozen_generator_protocol.md) and [UpdateROUGE analysis](research/v26_update_rouge_dev300.md). The fusion, similar-match, and 914-item silver figures were supplied for the final presentation and report; their per-item prediction and adjudication files are not yet archived in this public repository. The **914-item silver subset is not the publisher's 914-example human-verified gold set**. No RevProof score on that gold set is claimed here.

## Task and evaluation

Let **x** be the old article, **E** the newly available prose and table evidence, and **y\*** a reference revision. A local edit chooses an address **z = (i, a, b, j)**: sentence **i**, character interval **[a, b)**, and cited evidence item **j**. The generator writes replacement **r**; a deterministic renderer constructs

> **Revised article = source before [a, b) ⊕ replacement r ⊕ source after [a, b).**

The prefix and suffix are copied exactly. If an obsolete relation extends outside the selected interval, a sentence-level or article-level edit is needed. A complete factual revision should support its new claims with the cited evidence, remove superseded claims, and preserve unaffected claims.

We report **full-article exact match** against the reference and **UpdateROUGE-1/2/Lsum** on text added relative to the old article. Candidate-pool unions and reference-address probes are diagnostics: they use target information after generation or as an intervention and must be read separately from selected system outputs. Human similarity review is another outcome, with its own adjudication process. The released [FRUIT task and data](https://github.com/google-research/language/tree/master/language/fruit) provide the edit representation and evaluation convention.

The local development pool contains 1,082 article IDs: 100 previously inspected, 300 fixed for the main development evaluation, and 682 reserved in the [split manifest](research/v25_frozen_development_split.json). The full-program experiments train on official publisher shards 0–7 and inspect shard 9 separately. The publisher's 914-item human-verified gold set is reserved for external evaluation.

## Model system

```mermaid
flowchart LR
    X["Old article x"] --> B["Sentence × evidence binding"]
    E["Cited prose + tables E"] --> B
    B --> Z["Two QA span locators<br/>interleave · deduplicate · top 8"]
    Z --> Q["Qwen3-14B local adapter<br/>4-bit NF4 · LoRA q/v"]
    E --> Q
    Q --> J["One-field JSON replacement<br/>parse + span/citation checks"]
    J --> R["Exact-copy splice<br/>x before span + r + x after span"]

    X --> P["Numbered article + evidence"]
    E --> P
    P --> F["Qwen3-14B program adapter<br/>4-bit NF4 · LoRA q/k/v/o"]
    F --> G["COPY(i) / EMIT(text, citations)"]
    G --> V["Program validation"]
    V --> A["Deterministic article rendering"]

    E --> T["Typed table alignment<br/>subject · row · column · value"]
    T --> C["Table-value candidate"]
    R --> S["Complete candidate outputs"]
    A --> S
    C --> S
```

The **local path** binds evidence to a sentence and span, asks Qwen for only the replacement phrase, validates a one-field JSON answer, and splices it into the source. Its address is proposed by two QA-style locators. This is the path behind the V26 300-article result. The [local evaluation implementation](span_editor/evaluate_generator_v26.py) preserves the top-eight proposal and first-valid-output protocol; the [replacement format](span_editor/focused_v17.py) defines the JSON and length checks.

The **program path** emits numbered source-copy markers and cited new text. The [program parser and renderer](span_editor/full_edit_v42.py) check copy order, citation bounds, output structure, and reconstruction; they do not substitute for semantic evidence verification. The [trainer](span_editor/train_full_edit_v42.py), [input preparation](span_editor/prepare_gold_v42.py), [inference](span_editor/evaluate_gold_v42.py), and [scorer](span_editor/score_gold_v42.py) are separate modules.

The [local expert](span_editor/local_expert_v42.py), [typed table candidate generator](span_editor/fusion_v40.py), and [fixed late-fusion policy](span_editor/fuse_experts_v42.py) exist in code. A learned relation-aware comparator with an explicit **KEEP** option is an experimental direction; it is not presented as the measured V26 baseline. The two Qwen adapters also have different training targets and are not a single jointly trained model.

### Training configurations

| Component | Local phrase editor | Full-program editor |
| --- | --- | --- |
| Backbone | Qwen3-14B, frozen 4-bit NF4 | Qwen3-14B, frozen 4-bit NF4 |
| Adapter | LoRA rank 8, alpha 16, dropout 0.05; q/v projections | LoRA rank 16, alpha 32; q/k/v/o projections |
| Target | Bounded replacement phrase | Cited copy/emit program |
| Training examples | 2,000 span and 3,000 sentence edits selected from article-disjoint training material | Up to 60,000 valid examples from official train shards 0–7 |
| Input / target cap | 512 / 64 tokens | 1,024 / 384 tokens during fitting |
| Objective | Teacher-forced token negative log-likelihood | Teacher-forced token negative log-likelihood |
| Inference | Up to eight locations; first admissible replacement | Greedy program generation and deterministic validation/rendering |

The full-program study uses checkpoints every 100 optimizer steps and a longer, 1,536-token inference input budget. These values describe the implementation and evaluation protocol, not a gold-test score.

## What the paired experiments show

**Location quality.** On the fixed 300-article local cohort, giving the V26 generator the reference edit location and cited evidence yields 113 exact revisions, compared with 71 when it must use predicted locations. The saved boundary audit assigns 66 of the 229 nonexact predicted outputs to a wrong sentence, 119 to a wrong span in the correct sentence, eight to uncited evidence, 35 to different realization at the correct span and citation, and one to no output.

**Candidate coverage versus selection.** On 100 inspected articles, the selected Qwen output is exact for 27. Post hoc exact-candidate coverage rises to 36 with the V28 pool and 44 with the V31 pool. These candidate unions show available alternatives, not achieved selection accuracy. A separate multi-location selector changes actual selected exact from **6/30 to 8/30**, with two gains and no losses; the later evidence-gated test remains **16/40 to 16/40**.

**Evidence visibility.** On the same 50 shard-9 development articles and at checkpoint 1,500, raising the inference cap from 1,024 to 1,536 tokens makes 11 long inputs valid. UpdateROUGE changes from **29.21/23.67/27.58** to **37.87/29.56/35.04**; full exact remains 2/50. At a fixed 1,536-token cap, checkpoint 3,000 reaches **40.75/31.86/38.60** and 3/50 exact. The [paired audit](research/v42_step1500_vs3000_audit.md) examines both improvements and residual relation errors.

![UpdateROUGE for the matched 50-article context and checkpoint probes](docs/figures/v42_dev50_update_rouge.svg)

**Generation scope.** On a different 200-article shard-9 sample with larger edits, the step-5,900 full-program model produces 198 structurally valid programs, changes 173 articles, and exactly matches eight references. Its UpdateROUGE is **41.22/31.61/37.30**. The median generated addition is 22 words, versus 53 in the references, indicating an update-coverage bottleneck on this cohort.

The [semantic architecture analysis](research/v39_semantic_generation_architecture.md) and [full-program design record](research/v41_to_v42_full_edit_gold_benchmark.md) document the decisions behind these studies. Negative paired experiments remain part of the research record: a synthetic-negative ranker reduced 9/30 local exact outputs to 4/30; a zero-shot 30B model changed 3/30 to 2/30 at fixed predicted positions. Neither is promoted as a system improvement.

## Repository map

| Path | Contents |
| --- | --- |
| [`span_editor/`](span_editor/) | Selectors, QA locators, Qwen editors, validators, fusion probes, and evaluators |
| [`research/`](research/) | Frozen protocols, article-level audits, architecture analyses, and experiment decisions |
| [`results/`](results/) | Small archived diagnostics; raw datasets and model weights are excluded |
| [`tools/`](tools/) | DataHub experiment orchestration and packaging |
| [`tests/`](tests/) | Unit and regression checks for editing and evaluation contracts |
| [`docs/`](docs/) | Runbooks and research figures |

The public repository contains code and a README; raw FRUIT data, model weights, and runtime checkpoints are not required for the course submission. A numerical result is reproducible only when its exact article IDs, checkpoint or adapter, prediction file, scoring code, and metric output are archived together.

## Selected references

- Logan IV et al. [FRUIT: Faithfully Reflecting Updated Information in Text](https://aclanthology.org/2022.naacl-main.269/). NAACL 2022.
- Mallinson et al. [FELIX: Flexible Text Editing Through Tagging and Insertion](https://aclanthology.org/2020.findings-emnlp.111/). Findings of EMNLP 2020.
- Mallinson et al. [EdiT5: Semi-Autoregressive Text Editing with T5 Warm-Start](https://aclanthology.org/2022.findings-emnlp.156/). Findings of EMNLP 2022.
- Hu et al. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). ICLR 2022.
- Dettmers et al. [QLoRA: Efficient Finetuning of Quantized LLMs](https://papers.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html). NeurIPS 2023.
- Parikh et al. [ToTTo: A Controlled Table-To-Text Generation Dataset](https://aclanthology.org/2020.emnlp-main.89/). EMNLP 2020.
