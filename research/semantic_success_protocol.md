# RevProof semantic success protocol, frozen before the next 100-row run

## Purpose and scope

The project's main outcome is a correct evidence-driven revision, rather than
string identity with FRUIT's silver wording. This protocol defines three
distinct outcomes so a relaxed criterion cannot silently become a claim of
perfect article editing. The next evaluation uses the 100 IDs in
`results/span_v2_frozen_dev/semantic_confirmation_next100.json`, frozen before
running the model on them. That file excludes three previously inspected,
disjoint 100-ID slices. No model checkpoint or threshold is selected using
the new slice.

## Row-level labels

1. **Article exact:** reconstructed article equals FRUIT's silver article
   byte-for-byte. This is automatic and remains a secondary metric.
2. **Complete semantic update:** the predicted revision changes the intended
   sentence; conveys every material new entity, value, date, role, and
   relationship requested by the silver target; and leaves no contradicted
   old fact. Paraphrases, abbreviations, punctuation, capitalization,
   citation formatting, and harmless retained context are allowed.
3. **Primary fact hit:** the intended sentence changes and the principal new
   entity, value, role, or location is identifiable and correctly related to
   the subject. A unique entity with a minor spelling/diacritic loss may
   count. Omitted *additional* descriptors (league, loan, interim status,
   county, formal title) are recorded separately and need not fail this
   label. A wrong person, team, numerical value, time point, table column, or
   target sentence fails. Retaining a directly contradictory old fact fails.
   A no-op fails even when the old and silver text are semantically similar.

Primary fact hit is intentionally a **partial-edit metric**. Report it by
that name; never describe it as full article correctness. For each row also
record (a) whether the changed fact is supported by *any* supplied evidence
item and (b) whether the prediction asserts an unsupported additional fact.
Evidence support is not required for primary fact hit, but it must be reported
separately. Resolve uncertain cases by recording `unclear`, not by assuming
success. Two independent reviewers should adjudicate disagreements for a
final research claim.

## Existing 100-row exploratory result

One reviewer applied this rubric retrospectively to the previously inspected
V2 predictions. The accompanying row-level file is
`results/span_v2_frozen_dev/semantic_review_100_exploratory.csv`.

| Outcome | V2, inspected 100 |
| --- | ---: |
| Article exact | 20/100 |
| Complete semantic update | 38/100 |
| Primary fact hit | 50/100 |

The 12 rows counted as primary hits but not complete updates are explicit in
the CSV. They include four recognizable names with spelling/diacritic damage
and eight revisions that identify the main value while omitting an additional
qualification. These judgments were made after viewing the outputs, are not
blinded, and may change under independent review. The 50/100 is therefore a
**development diagnostic**, not a confirmed 50% generalization result. The
new frozen 100 will test the already defined rubric without further model
selection.

Automated `edit_content_f1 >= 0.5` gives 56/100 on the same predictions but
is **not** a correctness rate: several rows with high overlap name the wrong
club or retain a wrong relationship. Keep that number as a diagnostic only.
