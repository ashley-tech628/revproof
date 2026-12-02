# V33 supported-data continuation experiment

The frozen V26 Qwen3-14B baseline has 113/300 oracle-location and 71/300
predicted-location full-article silver exact matches. On its first 100 frozen
articles, the corresponding counts are 44 and 27. V31's multi-location
candidate union is 44/100, with 75/100 tested locations silver-reachable.

V33 tests whether additional training data improves generation at **fixed**
locations. It starts from the exact V21 adapter used by V26, excludes all
articles used to train V21, and selects new short V2/V10 edits. The training
filter requires every novel content token in the marked new span to occur in
one cited evidence item. This is deliberately conservative surface support,
not a factual-support guarantee. For each selected edit, training includes the
gold bounded span, at most one reconstructable neighboring window, and the
existing scarce older-evidence null target if applicable. The prompt and
output JSON format are unchanged.

The CPU preparation stage prints selected article counts by V2/V10 origin,
positive/negative examples, token-limit exclusions, training steps, and input
hashes before GPU training. The run requires at least 500 new V10 articles and
1,000 new articles overall. Checkpoints and final adapter are stored in
`runs/v33_supported14_pilot` by default so a DataHub login interruption can
resume from a complete checkpoint.

Evaluation fixes both locations to the saved V26 results. The oracle condition
uses the silver gold location/reference only as a diagnostic. The predicted
condition uses V26's unchanged selected candidate. V33 and V21 each generate
at these exact same inputs, and the summary reports paired gains and losses.
The first 100 rows also report the union of V31's saved candidates and V33's
new top-one output; this remains a posthoc candidate ceiling.

Run 30 rows first. Extend to 300 only if the generator shows a positive paired
oracle signal without a large increase in invalid responses. Compare the
complete 300-row result to 113 oracle and 71 predicted baseline hits. Keep the
682 reserved development IDs untouched until the training and selection rule
are fixed. A later proper comparison should train an equal-step unfiltered
continuation control, so any gain can be attributed to support filtering
rather than additional steps alone.

The FRUIT authors document evidence-support gaps in distantly supervised
edits and supply a human-corrected evaluation set:
https://aclanthology.org/2022.naacl-main.269/
