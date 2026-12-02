# EDIT5 v8, 1000-step pilot: paired review

Input: `revproof_edit5_v8_pilot1000_review.tgz`, 20 previously inspected FRUIT
development IDs. This is a diagnostic, not a fresh or blind estimate.

## What the run established

- Training stopped at global step 1000, epoch 0.190, after approximately 51
  minutes. `train_steps_per_second` in the Trainer report uses the planned
  3000 steps and should not be read as achieved throughput.
- The archived v4 editor is exact on 4/20. V8 is exact on 3/20. The exact IDs
  overlap on two items; v4 gets two more, v8 one more. An oracle that picks the
  correct system per example would get only 5/20.
- V8's raw edit-content F1 is 0.347 versus v4's 0.314. This increase is small
  and does not establish factual support.
- The v8.2 checker incorrectly accepted parenthesized references to absent
  evidence after valid references. Rechecking saved predictions with the fixed
  parser finds 14/20 valid plans, 6 rejected, 14 changed, 3 exact, and mean
  edit-content F1 0.328. The six failures are five bad reference IDs and one
  bad copy order. The corrected parser also allows genuine evidence-ID gaps
  such as `(0) ... (3) ... (5) ...` in official inputs.
- The legacy gold renderer differs from the corrected renderer on 2/20 items
  because the old generic reference regex removed parenthesized numbers in
  literal text. Exact scores above use corrected gold.

## Failure modes

1. **Copy placement:** In 10/20 outputs, V8 copied a source sentence that the
   silver target replaced. It often appended a new sentence while retaining
   the outdated one. For ID 28645469 it generated the correct corrected Uganda
   party name, but left the incorrect original party name in the article. This
   is useful partial progress but an unusable final article.
2. **Content:** Giving the model the oracle copy pattern while keeping its
   generated replacement text still yields only 3/20 exact. Copy placement
   alone is therefore insufficient to reach the exact-match target.
3. **Table relations:** For ID 36479340, the evidence row has `Team=Asia Euro
   United`, `Manager=Sok Veasna`, `Captain=Lay Raksmey`. V8 wrote that Lay
   Raksmey plays *for Sok Veasna*, copying the manager field into the team
   slot. A number/entity-presence check cannot detect this.
4. **Conflicting evidence:** For ID 49473779, V8 changed the constituency
   representative to Haji Shah Baig based on a 2015 list while another item
   lists Janbaz Khan. The model needs evidence-time and field selection, not
   merely more citation markers.
5. **Near misses:** ID 43511708 differs only in the Unicode spelling of
   București; ID 54988405 updates the club but omits the league description;
   ID 59878478 is a close factual paraphrase. Exact match counts these as
   errors. They deserve manual factual review. ID 54323971 is exact but the
   reference itself contains the malformed phrase “plays as a for”.
6. **Numeric edits:** 0/3 exact. The three items need separate reporting.

## Decision

Do not resume the remaining 2000 steps yet. At 0.19 epoch, further training
could help the model learn the EDIT5 format, but the observed failure modes
also include wrong table columns and unsupported content. There is no
evidence that the remaining compute will deliver a large accuracy jump.

Next architecture experiment: extract table headers and the subject's row,
predict an explicit `(source sentence, old field, new field, evidence row,
column)` plan, and replace only the corresponding source span. Train a
relation-aware verifier with hard negatives made by swapping columns and
rows. Keep the full-sentence V8 output as a proposal for cases that cannot be
expressed as a slot replacement, with abstention until verified. Evaluate
sentence location, evidence row/column selection, edit realization, numeric
edits, and human factual support separately on pre-registered unseen IDs.
