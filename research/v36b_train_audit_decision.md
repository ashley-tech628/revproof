# V36b fresh training audit decision

The independent 50-row audit of the 1,200 selected training articles yields
33 suitable supervised targets, 10 unsuitable targets, and 7 unresolved from
the cited item and article context exported here. The audit is deterministic
and small; these counts diagnose label noise but are not a population error
estimate or a factuality score. The per-row review is in
`v36b_train_audit50_review.csv`.

## Unsuitable examples

* 6, 7, 42, 47: the cited update is plausible, but the replacement is
  ungrammatical or lacks sentence punctuation. Example 6 says "plays for as".
* 9: "near Pietermaritzburg" does not establish the retained 10 km distance.
* 12: a historical Acting Gauleiter appointment is applied to a different
  final-month time period.
* 25: a 2018 Championship award nomination does not establish the club's
  league in the updated sentence.
* 39: the cited roster places Tyler Crapigna with Toronto Argonauts while
  the replacement says Montreal Alouettes.
* 44: a list containing Canal+ Afrique does not establish identity with the
  old CanalSat Afrique service.
* 46: the county table says Viken, while the replacement retains Akershus as
  "in Akershus in Viken county".

The `old_relation_removed_proxy` fires on six of the ten rejected rows. It
cannot be used as a training-quality check. The V36b surface gate blocked
obvious failures in the first audit, but the fresh audit still found semantic
relation errors and malformed target sentences. It would be misleading to
spend the 150 training steps on the current 1,200 targets and interpret a
negative result as evidence against sentence replacement.

## Next inexpensive pilot

Use a smaller, high-confidence subset with explicit `Player/Name -> To/Joined`
table cells and a complete, grammatical replacement sentence. Exclude rows
with ambiguous identities, current/past status mismatches, or stale clubs or
counties left in the target. On this audit, seven explicit transfer rows are
suitable and one is malformed. First count and audit a fresh subset on CPU.
If enough articles survive, train a 50-step checkpoint and compare it with
the frozen 14B baseline on the fixed hard-30 set, also reporting the transfer
subgroup. Only extend training if there are paired gains without comparable
losses. The broader document-editing objective is still unmet by a
transfer-only pilot, so its result must not be reported as overall accuracy.
