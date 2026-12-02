"""Bounded evidence-plan revision of an existing generative edit.

Only deletes source-carried loan/league clauses after a named transfer table
confirms the destination. It never chooses an output using a silver target.
"""

import re
import unicodedata

from span_editor.relation_gate_v36 import old_subject, same_subject
from span_editor.table_alignment_v36 import align_table_row


NAME_HEADER = re.compile(r"^(?:name|player)$", re.I)
TO_HEADER = re.compile(r"^(?:to|joined|to club|moving to)$", re.I)
FROM_HEADER = re.compile(r"^(?:from|from club|moving from)$", re.I)
FEE_HEADER = re.compile(r"^(?:fee|mode of transfer|notes/fee)$", re.I)
TRANSFER_TITLE = re.compile(r"\b(?:transfers out|players out|released|transfers)\b", re.I)
DATE_HEADER = re.compile(r"^(?:date|date from|exit date)$", re.I)
LOAN = re.compile(r"\bon loan from\s+(?:club\s+)?(.+?)(?=,|\.\s|\.$|\s+and\s+the\b|$)", re.I)
LEAGUE = re.compile(
    r"\bin\s+((?:the\s+)?(?:[A-Z][\w-]*\s+){0,4}"
    r"(?:League|Soccer|Premiership|Championship))\b")


def normalized_words(value):
    value = unicodedata.normalize("NFKD", value.casefold())
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return re.findall(r"[^\W_]+", value, re.UNICODE)


def contains_name(text, name):
    haystack, needle = normalized_words(text), normalized_words(name)
    return bool(needle and any(haystack[i:i + len(needle)] == needle
                               for i in range(len(haystack) - len(needle) + 1)))


def transfer_row(evidence):
    aligned = align_table_row(evidence)
    if aligned["status"] != "ragged_columns" or aligned["header_count"] != aligned["value_count"] + 1:
        return aligned
    # Some serialized transfer tables omit the leading date cell. Repair only
    # that known shape; any other ragged row remains unusable.
    before, rest = evidence.split("[HEADER]", 1)
    header, row = rest.split("[ROW]", 1)
    names = [x.strip() for x in header.split("[COL]")[1:]]
    values = [x.strip() for x in row.split("[COL]")[1:]]
    if (not DATE_HEADER.fullmatch(names[0]) or
            not NAME_HEADER.fullmatch(names[1]) or
            not any(TO_HEADER.fullmatch(x) for x in names) or
            not values or not values[0]):
        return aligned
    return {"status": "aligned", "title": before.strip(),
            "fields": [{"header": name, "value": value}
                       for name, value in zip(names, [""] + values)],
            "alignment_repair": "omitted_leading_date"}


def plan_transfer(old_sentence, evidence):
    """Return (fact plan, abstention reason) using source and evidence only."""
    aligned = transfer_row(evidence)
    if aligned["status"] != "aligned":
        return None, "not_aligned_table"
    if not TRANSFER_TITLE.search(aligned["title"]):
        return None, "not_transfer_table"
    fields = aligned["fields"]
    names = [f["value"] for f in fields if NAME_HEADER.fullmatch(f["header"]) and f["value"]]
    targets = [f["value"] for f in fields if TO_HEADER.fullmatch(f["header"]) and f["value"]]
    if len(names) != 1 or len(targets) != 1 or not same_subject(old_subject(old_sentence), names[0]):
        return None, "identity_or_destination_ambiguous"
    origins = [f["value"] for f in fields if FROM_HEADER.fullmatch(f["header"]) and f["value"]]
    if origins and (len(origins) != 1 or not contains_name(old_sentence, origins[0])):
        return None, "source_club_mismatch"
    destination = targets[0].strip()
    if contains_name(old_sentence, destination):
        return None, "destination_already_in_source"
    fees = [f["value"].strip() for f in fields if FEE_HEADER.fullmatch(f["header"])]
    fee = fees[0] if len(fees) == 1 else ""
    if re.search(r"\bloan\b", aligned["title"] + " " + fee, re.I):
        transfer_status = "loan"
    elif fee and re.search(r"\b(?:released|free|permanent|sold)\b", fee, re.I):
        transfer_status = "explicit_nonloan"
    else:
        transfer_status = "unknown"
    return {"player": names[0], "origin": origins[0] if origins else None,
            "destination": destination, "fee": fee,
            "transfer_status": transfer_status, "evidence_title": aligned["title"],
            "alignment_repair": aligned.get("alignment_repair")}, None


def revise_sentence(old_sentence, generated_sentence, evidence):
    """Return revised sentence or the original with a documented reason.

    The revision is deletion-only; destination must already occur in the
    generator's output. This limits risk but cannot fix a wrong destination.
    """
    plan, reason = plan_transfer(old_sentence, evidence)
    if plan is None:
        return generated_sentence, {"status": "abstain", "reason": reason}
    if not generated_sentence or not contains_name(generated_sentence, plan["destination"]):
        return generated_sentence, {"status": "abstain", "reason": "destination_absent", "plan": plan}
    if not same_subject(old_subject(generated_sentence), plan["player"]):
        return generated_sentence, {"status": "abstain", "reason": "generated_subject_mismatch", "plan": plan}
    if not generated_sentence.rstrip().endswith((".", "!", "?")):
        return generated_sentence, {"status": "abstain", "reason": "incomplete_sentence", "plan": plan}
    revised = generated_sentence
    edits = []
    source_loan = LOAN.search(old_sentence)
    candidate_loan = LOAN.search(revised)
    if source_loan and candidate_loan:
        if plan["transfer_status"] != "explicit_nonloan":
            return generated_sentence, {"status": "abstain", "reason": "loan_status_uncertain", "plan": plan}
        source_parent = normalized_words(source_loan.group(1))
        candidate_parent = normalized_words(candidate_loan.group(1))
        if source_parent != candidate_parent:
            return generated_sentence, {"status": "abstain", "reason": "loan_parent_changed", "plan": plan}
        # Delete the old loan clause, including its preceding comma if present.
        start = candidate_loan.start()
        if revised[:start].endswith(", "):
            start -= 2
        revised = revised[:start].rstrip() + revised[candidate_loan.end():]
        edits.append("removed_stale_loan")
    for match in LEAGUE.finditer(old_sentence):
        clause = match.group(0)
        # Only remove an old league phrase copied literally into the new
        # destination's sentence. Do not rewrite a newly generated league.
        if clause.casefold() in revised.casefold():
            revised = re.sub(re.escape(clause), "", revised, count=1, flags=re.I)
            edits.append("removed_old_league")
            break
    if not edits:
        return generated_sentence, {"status": "abstain", "reason": "no_safe_clause", "plan": plan}
    revised = re.sub(r"\s+([,.!?])", r"\1", revised)
    revised = re.sub(r" {2,}", " ", revised).strip()
    if (not contains_name(revised, plan["destination"]) or
            not revised.endswith((".", "!", "?")) or
            len(revised) >= len(generated_sentence)):
        return generated_sentence, {"status": "abstain", "reason": "failed_postcheck", "plan": plan}
    return revised, {"status": "revised", "edits": edits, "plan": plan}
