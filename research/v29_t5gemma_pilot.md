# V29: trained T5Gemma candidate probe

Train `google/t5gemma-l-l-ul2-it` with LoRA on 2,000 V2 article edits and 3,000 article-disjoint short V10 edits. Each training input contains an old sentence with a marked span and one cited evidence item. The target is the replacement phrase. The code checks V2 development ID separation and records data, prompt, and code hashes. One pass uses batch size four and complete-checkpoint resume.

Evaluation reuses the frozen first 100 V26 predictions and V28 locations. It does not run another locator or Qwen inference. At each distinct location, the trained T5 branch emits up to two phrases. Deterministic splicing yields complete article revisions. Gold is used only after generation to calculate individual and union exact counts. The first run stops after 30 articles; rerun the same script with `100` to resume.

The key diagnostic is `t5_extra_beyond_v28`. If it is zero or very small on 30 articles, do not spend time training a selector. If it shows new correct candidates, complete 100 articles and inspect errors before any ranker training. Candidate union is an oracle upper bound; it is not deployed editing accuracy or evidence verification.
