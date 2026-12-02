# V36 training audit and next CPU gate

The first deterministic 50-row training audit was judged from the exported
old sentence, silver replacement, and cited item. It contains 26 supported
edits, 10 clear evidence failures, and 14 that need more article context.
These are curation judgments, not independent factuality scores.

Clear failures include a different player with the same first name (row 2),
an election *candidate* written as the winner (19), a southbound statement
used to update a northbound stop (21), a loan described as ended but written
as current (29), a see-also list used to assert adjacency (39), and a route
description used to assert endpoints (48). The initial lexical overlap
criterion admitted all of them. The old-relation-removal proxy counted any
removed token near a relation word and does not establish that a stale fact
was correctly removed.

The V36b gate checks entity identity in table rows, target values in explicit
value columns, article title and body together for a few direct relations,
and obvious temporal/directional conflicts. On this *same* audit it retains
19 of the 26 supported cases, one uncertain case, and no clear failures. This
is a development sanity check, not an unbiased estimate. It will also discard
valid edits; the next audit must be drawn from a freshly selected pool.

## DataHub: CPU preparation only

Upload `revproof_v36b_relation_gate_patch.zip` to your DataHub home directory,
then run:

```bash
cd ~/revproof
unzip -o ~/revproof_v36b_relation_gate_patch.zip -d ~/revproof
V36_STAGE=prepare bash tools/run_v36_sentence_datahub.sh
```

The output goes to the new `runs/v36b_sentence14_pilot150` directory. A minimum
of 600 examples is required for the 150-step, batch-four pilot. If the gate
selects fewer than 600, report the error and counts; do not weaken the gate
merely to meet a target number. The prepare stage does not load model weights
or use GPU training.

Download `runs/v36b_sentence14_pilot150/manual_train_audit50.jsonl` and send
it for fresh review. Its rows include `previous_sentence` and
`next_sentence`, which were missing in the first audit. Do not start training
until this fresh audit has been reviewed. If it is clean enough, train using
`V36_STAGE=train bash tools/run_v36_sentence_datahub.sh`; evaluate with
`V36_STAGE=eval bash tools/run_v36_sentence_datahub.sh`. The frozen hard-30
evaluation remains paired with the same 14B baseline and includes no new
validation tuning.
