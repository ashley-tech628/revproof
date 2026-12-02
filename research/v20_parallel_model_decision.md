# Parallel generator experiments after V18

The key comparison is a small factorial design, not a sequence of unrelated
model swaps:

| Arm | Base model | Training windows/edit | Question |
| --- | --- | ---: | --- |
| V17 reference | Qwen3-8B | 1 | Existing 23/100 predicted, 38/100 gold-location oracle |
| V19 | Qwen3-8B | up to 2 | Does boundary-aligned supervision help? |
| V20 scale | Qwen3-14B | 1 | Does greater capacity help under the same labels? |
| V20 family | Mistral NeMo 12B Instruct | 1 | Does another instruction-tuned family help? |

V20 uses the same 5,000 selected edits, exact V17 prompt/targets (verified on
the first 100 local development rows), batch size, learning rate, one-pass
schedule, and first-valid candidate order. The model and its tokenizer are
the independent variable. Both models are trainable with the existing
Transformers causal-LM/QLoRA route. Qwen3-14B has 14.8B parameters and an
Apache 2.0 checkpoint [Qwen model card](https://huggingface.co/Qwen/Qwen3-14B).
Mistral NeMo is a distinct 12B instruction model with Apache 2.0 weights and
a conventional decoder architecture [Mistral release](https://mistral.ai/news/mistral-nemo/).
[Hugging Face quantization guidance](https://huggingface.co/docs/transformers/en/quantization/selecting)
supports NF4/PEFT fine-tuning, but actual 24 GB MIG fit must be checked on
the user's GPU; published memory examples are not a guarantee for this code.

Qwen3-14B has been tried zero-shot on a similar inspected slice, with about
4-5/20 exact depending on prompt and boundary checks. That does not answer
whether task-specific training helps. Conversely, V12's short-window FLAN-T5
run at 500 steps was below V2, so a larger T5 rerun is not the first parallel
experiment. Gemma 3 12B requires accepting a gated license, and Qwen3.5-9B
uses a newer multimodal/hybrid loading path; neither is the lowest-friction
controlled model comparison on the present DataHub environment.

Each arm should first run the same 20 articles as a smoke check: verify no
systematic KEEP/invalid JSON, record oracle and predicted exact, edit-content
F1, and generated examples. Then run the paired 100 with the same candidates
and compare row-level wins/losses. Do not select a model solely from 20
previously inspected rows. If a model improves the gold-location oracle but
not predicted exact, prioritize location and candidate scoring. If it improves
neither, spend the next GPU budget on different supervised examples and
evidence disambiguation rather than more parameter scale. A paper-quality
claim needs a held-out article-disjoint set and human evidence-supported
semantic review.

Two 12-14B QLoRA runs cannot fit simultaneously on the same 24 GB MIG slice.
They can run concurrently only on separate GPU allocations. All model caches,
adapters, and evaluation outputs use `/tmp` to avoid the DataHub home quota.
