"""Multi-span, copy-preserving sentence plans for evidence-grounded editing."""

from difflib import SequenceMatcher
import json
import re

from span_editor.v4_plan import table_fields


_TOKEN = re.compile(r"\w+|[^\w]+", re.UNICODE)


def evidence_view(item):
    fields = table_fields(item)
    if not fields:
        return item
    title = item.split("[HEADER]", 1)[0].strip()
    return title + "\n" + "\n".join(f"{name}: {value}" for name, value in fields)


def plan_prompt(row, sentence_index, evidence_ids):
    sentences = row["source_sentences"]
    if isinstance(evidence_ids, int):
        evidence_ids = [evidence_ids]
    evidence_ids = list(dict.fromkeys(evidence_ids))
    if not evidence_ids or any(not 0 <= i < len(row["evidence_items"]) for i in evidence_ids):
        raise ValueError("invalid visible evidence IDs")
    evidence_text = "\n".join(
        f"Evidence ({i}): {evidence_view(row['evidence_items'][i])}"
        for i in evidence_ids)
    return (
        "Update only the old sentence from the numbered evidence. "
        "Output one JSON object with evidence_id and edits. "
        "Each edit has character offsets s and e, the exact old substring, "
        "and its replacement new text. Use several edits when facts in different "
        "places change. Leave every other character unchanged.\n"
        f"Previous: {sentences[sentence_index - 1] if sentence_index else '(none)'}\n"
        f"Old sentence: {sentences[sentence_index]}\n"
        f"Next: {sentences[sentence_index + 1] if sentence_index + 1 < len(sentences) else '(none)'}\n"
        f"{evidence_text}\n"
        "JSON:"
    )


def tokens(text):
    return [(m.group(), m.start(), m.end()) for m in _TOKEN.finditer(text)]


def gold_plan(old, new, evidence_id):
    """Deterministic token-level edit plan with exact round-trip."""
    original = tokens(old)
    updated = tokens(new)
    matcher = SequenceMatcher(None, [t[0] for t in original],
                              [t[0] for t in updated], autojunk=False)
    edits = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        s = original[i1][1] if i1 < len(original) else len(old)
        e = original[i2 - 1][2] if i2 > i1 else s
        a = updated[j1][1] if j1 < len(updated) else len(new)
        b = updated[j2 - 1][2] if j2 > j1 else a
        edit = {"s": s, "e": e, "old": old[s:e], "new": new[a:b]}
        if edits and s - edits[-1]["e"] <= 1:
            previous = edits[-1]
            gap = old[previous["e"]:s]
            previous["new"] += gap + edit["new"]
            previous["e"] = e
            previous["old"] = old[previous["s"]:e]
        else:
            edits.append(edit)
    plan = {"evidence_id": evidence_id, "edits": edits}
    assert apply_edits(old, plan, max_edits=len(edits)) == new
    return plan


def apply_edits(old, plan, max_edits=12):
    if not isinstance(plan, dict) or set(plan) != {"evidence_id", "edits"}:
        raise ValueError("invalid plan object")
    edits = plan["edits"]
    if (not isinstance(plan["evidence_id"], int) or
            isinstance(plan["evidence_id"], bool) or
            not isinstance(edits, list) or len(edits) > max_edits):
        raise ValueError("invalid evidence or edit count")
    previous_end = 0
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"s", "e", "old", "new"}:
            raise ValueError("invalid edit fields")
        s, e = edit["s"], edit["e"]
        if (type(s) is not int or type(e) is not int or
                not 0 <= s <= e <= len(old) or s < previous_end or
                not isinstance(edit["old"], str) or
                not isinstance(edit["new"], str) or
                old[s:e] != edit["old"] or edit["old"] == edit["new"]):
            raise ValueError("edit does not match source")
        previous_end = e
    updated = old
    for edit in reversed(edits):
        updated = updated[:edit["s"]] + edit["new"] + updated[edit["e"]:]
    return updated


def serialize(plan):
    return json.dumps(plan, ensure_ascii=False, separators=(",", ":"))


def parse_plan(answer, old, allowed_evidence_ids, max_edits=12):
    try:
        plan = json.loads(answer)
        if isinstance(allowed_evidence_ids, int):
            allowed_evidence_ids = [allowed_evidence_ids]
        if plan["evidence_id"] not in allowed_evidence_ids:
            raise ValueError("evidence ID mismatch")
        updated = apply_edits(old, plan, max_edits)
        if not plan["edits"]:
            return None, old, []
        return plan, updated, []
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None, old, ["invalid_edit_plan"]
