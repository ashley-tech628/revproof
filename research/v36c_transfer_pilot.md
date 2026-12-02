# V36c transfer-only CPU preflight

V36b's fresh training audit found 33 suitable replacements, 10 unsuitable
replacements, and 7 uncertain cases among 50. A 150-step continuation on
that pool would conflate sentence-replacement quality with label noise.

V36c narrows the short pilot to aligned tables with a named player and an
explicit `To` or `Joined` destination under `Transfers out`, `Players out`,
or `Released`. It requires the destination to appear in a complete replacement
sentence, a substantive old content token to be removed, and no loan fee.
The first V36b audit had six such survivors, all judged suitable, but this is
an in-sample check. The next selected 50 must be reviewed independently.

This targets one failure mode only: updating a player's team while removing
the old team. It cannot establish general document-editing gains.

## DataHub CPU preparation

Upload `revproof_v36c_transfer_patch.zip` to `~`, then:

```bash
cd ~/revproof
unzip -o ~/revproof_v36c_transfer_patch.zip -d ~/revproof
V36_STAGE=prepare bash tools/run_v36_sentence_datahub.sh
cp runs/v36c_transfer14_pilot50/manual_train_audit50.jsonl \
  ~/v36c_manual_train_audit50.jsonl
```

The output directory is new, so V36b protocol and files stay intact. The
default is a minimum of 150 and maximum of 400 distinct articles, 50 training
steps, batch size 4, checkpoints at steps 25 and 50. Preparation uses CPU;
there is no GPU training yet. If fewer than 150 qualify, keep the failure
counts and stop. Do not relax the gate just to meet the threshold.

After the fresh audit is accepted, run the existing runner with
`V36_STAGE=train` and later `V36_STAGE=eval`. The evaluator compares paired
outputs on the frozen hard-30 set, and the transfer subgroup should be
reported separately from the overall score.
