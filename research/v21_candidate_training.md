# V21: train on locator-proposed windows

The paired V20 pilot had 14/20 articles with a cited, exact-splice-capable
candidate among the top eight, but only seven had any generated exact answer.
The V20 generator was trained on gold windows only. V21 tests the direct
distribution-mismatch hypothesis by collecting V16 locator proposals on
training articles, extracting exact replacement targets only when a proposal
can reconstruct the silver sentence, and keeping the gold window as an
anchor. Other proposals are skipped, not labelled KEEP. The scarce historical
wrong-evidence negative remains as in V17/V20.

The proposal builder uses the gold sentence and silver-cited evidence to
isolate *boundary quality* from sentence/evidence selection during training.
Inference uses exactly the same V2/V16 candidate pool and Qwen3-14B base
as V20. The model comparison is therefore paired. This is not a test of a new
locator or an estimate of factual support. Full evaluation needs human review
of primary fact, evidence, qualifier, and unrelated changes. The FRUIT paper
explicitly distinguishes silver training from human-supported gold evaluation
and warns that lexical overlap can obscure edit quality.

The DataHub runner saves QLoRA optimizer checkpoints every 100 steps and
resumes from the latest complete one. Model/proposal/data hashes are recorded
in the training protocol. The script evaluates 20 inspected dev articles as
a smoke check; promotion requires a paired 100-row evaluation and a separate
article-disjoint test.
