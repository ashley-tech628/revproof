"""Evidence and edit-range gate for V38's likelihood-selected alternatives.

This is a high-precision pilot policy, not a factual entailment verifier.
"""

import re

from span_editor.evidence_plan_v37 import contains_name
from span_editor.select_multiloc_v38 import choose
from span_editor.table_alignment_v36 import align_table_row


OBSOLETE_RELATION = re.compile(
    r"\b(?:loan|league|division|championship|premier|club)\b", re.I)
OLD_PROPER_LOCATION = re.compile(r"\bin\s+(?:the\s+)?[A-Z][A-Za-z-]*")


def trial_location(trial):
    return trial.get("location") or trial.get("candidate")


def direct_table_value(source, trial):
    """Require a literal output value paired with an old-sentence entity."""
    location = trial_location(trial)
    if location is None:
        return False
    sid, eid = location["sentence_index"], location["evidence_id"]
    if not (0 <= sid < len(source["source_sentences"]) and
            0 <= eid < len(source["evidence_items"])):
        return False
    aligned = align_table_row(source["evidence_items"][eid])
    if aligned["status"] != "aligned":
        return False
    phrase = (trial.get("answer") or {}).get("phrase")
    if not isinstance(phrase, str) or not phrase:
        return False
    fields = aligned["fields"]
    values = [f["value"].strip() for f in fields if f["value"].strip()]
    old = source["source_sentences"][sid]
    return (any(phrase.casefold().strip() == value.casefold() for value in values)
            and any(value.casefold() != phrase.casefold().strip()
                    and len(value) >= 4 and contains_name(old, value)
                    for value in values))


def range_gate(source, baseline_location, trial, baseline_replacement=None):
    """Reject a shorter edit that leaves a source relation the baseline removed."""
    location = trial_location(trial)
    if location is None:
        return False, "missing_alternative_location"
    sid, eid = location["sentence_index"], location["evidence_id"]
    if not (isinstance(sid, int) and isinstance(eid, int) and
            0 <= sid < len(source["source_sentences"]) and
            0 <= eid < len(source["evidence_items"])):
        return False, "invalid_alternative_location"
    if baseline_replacement is not None:
        old_sentence = source["source_sentences"][sid]
        new_sentence = trial["prediction"].get("replacement", "")
        evidence = source["evidence_items"][eid]
        if (re.search(r"\bon loan from\b", old_sentence, re.I) and
                re.search(r"\bon loan from\b", new_sentence, re.I) and
                not re.search(r"\bon loan from\b", baseline_replacement, re.I) and
                not re.search(r"\bloan\b", evidence, re.I)):
            return False, "unsupported_old_loan_restored"
    if baseline_location is None:
        return (True, "direct_table_pair") if direct_table_value(source, trial) else (
            False, "no_baseline_location_or_table_pair")
    if location["sentence_index"] != baseline_location["sentence_index"]:
        return (True, "direct_table_pair") if direct_table_value(source, trial) else (
            False, "different_sentence_without_table_pair")
    a, b = baseline_location["start"], baseline_location["end"]
    c, d = location["start"], location["end"]
    if max(a, c) >= min(b, d):
        return False, "disjoint_span"
    old = source["source_sentences"][location["sentence_index"]]
    retained = old[a:min(c, b)] + " " + old[max(a, d):b]
    if OBSOLETE_RELATION.search(retained) or OLD_PROPER_LOCATION.search(retained):
        return False, "old_relation_left_outside_edit"
    return True, "same_sentence_without_stale_residue"


def safe_choose(source, qwen, trials):
    """Filter unsupported edits before ranking, using no silver target fields."""
    safe, original_indices, reasons = [], [], []
    for i, trial in enumerate(trials):
        if trial.get("status") != "valid" or not trial.get("prediction"):
            continue
        accepted, reason = range_gate(source, qwen.get("selected_candidate"), trial,
                                      qwen["predicted"].get("replacement"))
        if accepted:
            safe.append(trial)
            original_indices.append(i)
            reasons.append(reason)
    selected_full, score_decision = choose(qwen, safe)
    if score_decision["origin"] == "baseline":
        return selected_full, {**score_decision, "v39_reason": "kept_baseline",
                               "safe_alternatives": len(safe)}
    local_index = score_decision["selected_trial_index"]
    return selected_full, {**score_decision,
                           "selected_trial_index": original_indices[local_index],
                           "v39_reason": reasons[local_index],
                           "safe_alternatives": len(safe)}
