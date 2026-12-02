# V37: evidence-planned revision of saved Qwen edits

## Why this experiment

The V36c 50-step transfer adapter improved some phrasing but had no exact
gain in the eight transfer rows of frozen hard30. It changed 19 of 30 predicted
outputs and made unsupported edits in unrelated topics. The 30B zero-shot
pilot also had no end-to-end gain on the same 30 rows. Another broad fine-tune
would have weak evidence of benefit.

V37 tests a smaller architecture change. Qwen3-14B continues to supply a
complete proposed edit, but an evidence planner parses an explicit transfer
table into player, destination, and fee. A deterministic revision branch checks
whether the generator copied the old `on loan from` or old league phrase into
the new club sentence. It deletes only that phrase and preserves the remaining
article. It abstains if person identity, destination, table columns, or baseline
sentence location are uncertain. This follows the general principle of bounded
post-generation evidence correction, rather than relying on a larger model to
make every edit correctly.

The table alignment repair accepts exactly one malformed pattern: an absent
leading Date cell with a visible Name and Moving to column. All other ragged
tables abstain. A fee of `Undisclosed` does **not** prove that a loan ended;
those cases abstain. Reviewers must inspect all revisions.

## Frozen pilot

- Inputs: existing V26 frozen 300-row Qwen baseline, original article, and
  evidence. No model download or GPU is needed.
- Rows: predeclared frozen development positions 131–230. The 682 reserved
  articles remain untouched. Earlier hard30 is useful only for mechanism
  sanity checks, not for selecting this policy.
- Selection: keep the baseline, except when the deterministic planner deletes
  a stale clause. Silver target fields are read only after all proposals are
  fixed. No posthoc oracle selection.
- Outputs: paired exact gains/losses and edit F1, plus a CSV of **every changed
  output** for human evidence review.

Go/no-go: require at least one supported paired gain without a factual loss.
If deletion improves semantic correctness but not silver exact match, report
that separately and decide whether to proceed to a generator conditioned on
the fact plan. If there is no useful revision or the loan status is
unsafe, stop this branch. Do not run a larger training job based on F1 alone.

## Architecture after a positive pilot

Train a Qwen sentence generator on explicit `player / old club / new club /
status` plans while retaining raw evidence, then obtain at most two complete
outputs per location. Train a comparator on real training-only generated
candidates with article, evidence, and output jointly visible. The comparator
must have a keep-baseline option. Judge candidate union only as an upper bound
and evaluate selected outputs on disjoint frozen articles. Current V37 does not
train or validate that larger system.

Related primary work: [FRUIT](https://aclanthology.org/2022.naacl-main.269/)
provides evidence-linked editing; [EdiT5](https://aclanthology.org/2022.findings-emnlp.156/)
uses explicit edit operations; [RARR](https://aclanthology.org/2023.acl-long.910/)
studies evidence-based post-editing. These motivate the design, but none proves
that V37 will improve this dataset.
