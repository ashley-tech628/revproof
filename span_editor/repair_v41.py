"""Evidence-conditioned local repair of an already generated sentence.

The quoted old substring must occur exactly once in the draft.  The rest of
the sentence, and every other article sentence, is copied by the caller.
"""

import json
import re

from span_editor.focused_sentence_v36 import evidence_block


SYSTEM = (
    "You are repairing one encyclopedia sentence against newer evidence. "
    "Compare the OLD sentence, the DRAFT edit, and the evidence. Remove an "
    "outdated team, league, loan, role, date, or number only when the evidence "
    "supports the correction. Preserve every still-supported clause. "
    "Return exactly one JSON object: {\"decision\":\"KEEP\"} when the draft "
    "needs no change, or {\"decision\":\"REPLACE\",\"old\":\"exact text in "
    "draft\",\"new\":\"replacement text\"}. Make the quoted old text unique "
    "in the draft. No explanation, markup, citation, or extra keys."
)
NUMBER = re.compile(r"\d+(?:[.,/–-]\d+)*")


def messages(old_sentence, draft, evidence, evidence_id=0):
    if not old_sentence or not draft or not evidence:
        raise ValueError("old sentence, draft and evidence are required")
    body = (f"OLD sentence: {old_sentence}\nDRAFT edit: {draft}\n"
            + evidence_block(evidence, evidence_id))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": body}]


def minimal_patch(draft, target, max_quote=320, max_new=320):
    """Return a deterministic one-quote edit that reconstructs the target."""
    if draft == target:
        return {"decision": "KEEP"}
    prefix = 0
    while prefix < min(len(draft), len(target)) and draft[prefix] == target[prefix]:
        prefix += 1
    suffix = 0
    while (suffix < len(draft) - prefix and suffix < len(target) - prefix and
           draft[-suffix - 1] == target[-suffix - 1]):
        suffix += 1
    end_d = len(draft) - suffix
    end_t = len(target) - suffix
    start = prefix
    # Insertion needs a nonempty unique anchor; also widen repeated quotes.
    while start > 0 and (start == end_d or draft.count(draft[start:end_d]) != 1):
        start -= 1
    while (start == end_d or draft.count(draft[start:end_d]) != 1) and end_d < len(draft):
        end_d += 1
        end_t += 1
    old, new = draft[start:end_d], target[start:end_t]
    if (not old or draft.count(old) != 1 or len(old) > max_quote or
            len(new) > max_new or draft.replace(old, new, 1) != target):
        return None
    return {"decision": "REPLACE", "old": old, "new": new}


def apply_answer(raw, draft, evidence, max_chars=650):
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except (json.JSONDecodeError, TypeError):
        return draft, "invalid_json"
    if not isinstance(value, dict):
        return draft, "invalid_json"
    if value == {"decision": "KEEP"}:
        return draft, "keep"
    if set(value) != {"decision", "old", "new"} or value["decision"] != "REPLACE":
        return draft, "invalid_schema"
    old, new = value["old"], value["new"]
    if (not isinstance(old, str) or not isinstance(new, str) or not old or
            len(old) > 320 or len(new) > 320 or "\n" in new or
            draft.count(old) != 1):
        return draft, "invalid_quote"
    # Added numbers must be visible in the old/draft or the supplied evidence.
    novel_numbers = set(NUMBER.findall(new)) - set(NUMBER.findall(old))
    if not novel_numbers <= (set(NUMBER.findall(evidence)) |
                             set(NUMBER.findall(draft))):
        return draft, "unsupported_number"
    result = draft.replace(old, new, 1)
    if not result or len(result) > max_chars or result == draft or "<edit>" in result:
        return draft, "invalid_result"
    return result, "replaced"
