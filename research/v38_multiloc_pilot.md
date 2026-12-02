# V38: short multi-location Qwen pilot on fresh frozen rows

## Decision after V37

V37 changed no output in rows 131–230. Its transfer-table deletion branch
covered too few of the baseline failures. In that cohort, 47 of 81 silver
nonexact outputs had the silver target sentence and cited evidence item, so
future generator training remains important; 34 also had a location or citation
mismatch, so candidate diversity has independent room to help.

V28 generated three Qwen3-14B edits at different V2-ranked locations for each
of the previously inspected first 100 frozen articles. The baseline was silver
exact in 27; at least one candidate was exact in 36. A purely label-free rule
that switches to the highest mean generation log probability only when it
exceeds the saved baseline by 0.02 nats per token gives an **exploratory**
32/100, five gains and zero exact losses, using those saved real candidates.
The implemented rule skips alternatives whose complete text duplicates the
baseline; 31 of 100 articles switch under this rule.
The rule changes many other outputs and has no demonstrated factual-support
gain. It must be frozen and tried on new articles.

## New experiment

- Cohort: frozen validation positions **231–260**, chosen before seeing their
  additional candidates. First 100 were used to set the score margin; 101–230
  have been inspected in intervening pilots. Positions 261–300 remain for a
  subsequent confirmation; the reserved 682 are untouched.
- Models: exact saved V26 selector, V2 locator, Qwen3-14B base and V21 adapter.
  Hashes are checked against the 300-row V26 protocol. No training or new
  model checkpoint is required.
- Generation: reuse saved baseline, generate at up to three distinct V2-ranked
  sentence/span locations. The same frozen Qwen adapter and deterministic
  decoding are used. Per-row files allow resumption after DataHub restarts.
- Selection: highest mean token log probability among new valid full edits,
  switching only for a gain of at least 0.02 over the saved baseline. Gold
  targets are read only after selection for paired metrics. Alternative
  locations can have different prompt contexts, so these probabilities are
  imperfectly calibrated.
- Output: achieved silver exact, paired gains/losses, candidate-union upper
  bound, edit-content F1, and a CSV of every switched output. Human review of
  evidence support and old-fact preservation is necessary before calling an
  apparent silver gain a success.

This is a **large generative model** experiment: Qwen3-14B generates the
replacement phrases; the selector chooses among complete generated edits. It
is not a trained fusion model yet. This short pilot estimates whether real
candidate diversity and a conservative selection rule help on new articles.
The research on [quality-aware decoding](https://aclanthology.org/2022.naacl-main.100/)
motivates looking beyond first-candidate generation, but its translation
results do not predict FRUIT performance. [RARR](https://aclanthology.org/2023.acl-long.910/)
motivates separately reviewing attribution and preservation.

If the 30-row pilot has supported gains and no material supported losses,
repeat the frozen policy on positions 261–300. If candidate union increases
but selected accuracy does not, use real train-only generated errors to train
a comparator with evidence, old sentence, candidate sentence, and an explicit
keep-baseline option. If candidate union barely increases, stop adding
locations and prioritize relation-aware generator data and human labels.
