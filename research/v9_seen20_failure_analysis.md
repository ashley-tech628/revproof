# V9 400-step field-copy pilot: failure audit

The uploaded `sentence_v9_predictions.jsonl` was aligned by ID and candidate
index with the archived V2 `span_v2_next100` predictions. This is a diagnostic
on 20 previously inspected development rows, not a blind score.

| Measure | Count |
| --- | ---: |
| V2 forced full exact | 5/20 |
| V9 raw full exact | 1/20 |
| Gold sentence and span among the eight V2 candidates | 9/20 |
| Gold sentence, span, and silver reference among candidates | 9/20 |
| Gold location with a copyable slot in cited evidence | 5/20 |
| Invalid copy-marker candidates | 55 |
| Invalid candidates containing one bare `Vn` marker | 50 |
| Mechanically valid after adding braces to that marker | 43 |
| Repaired candidates whose phrase matches the silver replacement | 0 |

The strict parser exposes a model error: outputs often contain `V6` rather than
`{V6}`. An offline, diagnostic-only marker repair makes many outputs parse, but
none becomes the silver replacement. Examples include `Bornem Abbey` in place
of `Mechelen` and `Ian Ayre` in place of `Nashville SC of Major League Soccer`.
Deploying the repair would accept unsupported field choices.

The next experiment should first raise candidate sentence/span recall, then
score evidence fields with an explicit pointer over structured cells. The
selected field value should be copied by code, while an editor handles the
surrounding grammatical phrase. Compare against the same saved V2 candidates
and report exact match, changed count, numeric exact, and human-reviewed factual
support. Do not infer improvement from the 20-row diagnostic.

Reproduce the audit with `python -m research.analyze_v9_seen --v9-predictions
<uploaded-jsonl> --v2-archive <v2-archive> --output <summary-json>`.
