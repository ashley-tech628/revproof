"""Auditable sentence-edit plans and conservative evidence checks for v4."""

from difflib import SequenceMatcher
import re


_NUMBER = re.compile(r"\d+(?:[.,/–-]\d+)*")
_WORD = re.compile(r"[\w’'-]+", re.UNICODE)
_CAPITALIZED = re.compile(r"\b[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'’.-]+\b")
_FUNCTION_WORDS = {"a", "an", "and", "at", "by", "for", "from", "in", "of",
                   "on", "the", "to", "was", "were", "with"}


def table_fields(item):
    if "[HEADER]" not in item or "[ROW]" not in item:
        return []
    header, rest = item.split("[HEADER]", 1)[1].split("[ROW]", 1)
    names = [x.strip() for x in header.split("[COL]")]
    values = [x.strip() for x in rest.split("[COL]")]
    if names and not names[0]:
        names.pop(0)
    if values and not values[0]:
        values.pop(0)
    # Publisher tables may put styling before the first real column.
    if (len(names) == len(values) + 1 and names and
            names[0].lower().startswith("bgcolor=")):
        names.pop(0)
    return list(zip(names, values)) if len(names) == len(values) else []


def prompt_table_fields(item):
    """Keep the table formatting used to train the existing v4 adapter."""
    if "[HEADER]" not in item or "[ROW]" not in item:
        return []
    header, rest = item.split("[HEADER]", 1)[1].split("[ROW]", 1)
    names = [x.strip() for x in header.split("[COL]") if x.strip()]
    values = [x.strip() for x in rest.split("[COL]") if x.strip()]
    return list(zip(names, values)) if len(names) == len(values) else []


def format_evidence(item):
    fields = prompt_table_fields(item)
    if not fields:
        return item
    title = item.split("[HEADER]", 1)[0].strip()
    return title + "\n" + "\n".join(f"{name}: {value}" for name, value in fields)


def prompt(row, sentence_index, evidence_id):
    sentences = row["source_sentences"]
    evidence = format_evidence(row["evidence_items"][evidence_id])
    return ("Decide whether this one sentence must be updated using ONLY the numbered evidence. "
            "Keep it if the evidence does not support a specific correction. "
            "Copy all other facts in the sentence. Output exactly KEEP or EDIT: followed by one complete corrected sentence.\n"
            f"Previous: {sentences[sentence_index - 1] if sentence_index else '(none)'}\n"
            f"Old sentence: {sentences[sentence_index]}\n"
            f"Next: {sentences[sentence_index + 1] if sentence_index + 1 < len(sentences) else '(none)'}\n"
            f"Evidence ({evidence_id}): {evidence}\nAnswer:")


def edit_prompt(row, sentence_index, evidence_id):
    """Prompt for a generator trained only on evidence-backed edits."""
    sentences = row["source_sentences"]
    evidence = format_evidence(row["evidence_items"][evidence_id])
    return ("Update this one sentence using ONLY the numbered evidence. "
            "Preserve every unrelated fact and write one complete corrected sentence. "
            "Output exactly EDIT: followed by that sentence.\n"
            f"Previous: {sentences[sentence_index - 1] if sentence_index else '(none)'}\n"
            f"Old sentence: {sentences[sentence_index]}\n"
            f"Next: {sentences[sentence_index + 1] if sentence_index + 1 < len(sentences) else '(none)'}\n"
            f"Evidence ({evidence_id}): {evidence}\nAnswer:")


def target(row, sentence_index, evidence_id):
    if sentence_index == row["edit_index"] and evidence_id in row["reference_ids"]:
        return "EDIT: " + row["replacement"]
    return "KEEP"


def parse_answer(answer):
    answer = answer.strip()
    if answer == "KEEP":
        return None, []
    if answer.startswith("EDIT: "):
        sentence = answer[6:].strip()
        if sentence and "\n" not in sentence and "[CONTEXT]" not in sentence:
            return sentence, []
    return None, ["invalid_answer_format"]


def changed_span(old, new):
    prefix = 0
    while prefix < min(len(old), len(new)) and old[prefix] == new[prefix]:
        prefix += 1
    suffix = 0
    while (suffix < min(len(old) - prefix, len(new) - prefix) and
           old[len(old) - suffix - 1] == new[len(new) - suffix - 1]):
        suffix += 1
    return prefix, len(old) - suffix, new[prefix:len(new) - suffix if suffix else len(new)]


def changed_new_fragment(old, new):
    """Expand a character edit to full words in the proposed sentence."""
    start, _, inserted = changed_span(old, new)
    end = start + len(inserted)
    def word_char(char):
        return char.isalnum() or char in "_'’–-"
    while start > 0 and word_char(new[start - 1]):
        start -= 1
    while end < len(new) and word_char(new[end]):
        end += 1
    return new[start:end]


def validate_edit(old, new, evidence_item, max_sentence_chars=800):
    """Reject unsupported surface facts; this is not a semantic entailment test."""
    reasons = []
    if not new or len(new) > max_sentence_chars or new == old:
        return ["empty_long_or_unchanged"]
    old_tokens = _WORD.findall(old.casefold())
    new_tokens = _WORD.findall(new.casefold())
    similarity = SequenceMatcher(None, old_tokens, new_tokens, autojunk=False).ratio()
    if similarity < 0.45:
        reasons.append("too_much_sentence_rewritten")
    new_numbers = set(_NUMBER.findall(new)) - set(_NUMBER.findall(old))
    if not new_numbers.issubset(set(_NUMBER.findall(evidence_item))):
        reasons.append("new_number_absent_from_evidence")
    start, end, inserted = changed_span(old, new)
    changed_text = changed_new_fragment(old, new)
    if start == end and not inserted.strip():
        reasons.append("no_content_change")
    evidence_words = {w.casefold() for w in _WORD.findall(evidence_item.replace("_", " "))}
    changed_caps = {w.casefold() for w in _CAPITALIZED.findall(changed_text)}
    if any(w not in evidence_words for w in changed_caps):
        reasons.append("new_named_word_absent_from_evidence")
    fields = table_fields(evidence_item)
    if fields:
        new_words = {w.casefold() for w in _WORD.findall(changed_text)}
        old_words = {w.casefold() for w in _WORD.findall(old)}
        novel = new_words - old_words - _FUNCTION_WORDS
        field_hits = [(header.casefold(), value) for header, value in fields
                      if novel and novel.issubset(
                          {w.casefold() for w in _WORD.findall(value)})]
        table_words = evidence_words
        if not novel or not novel.issubset(table_words):
            reasons.append("new_content_absent_from_table")
        if field_hits:
            lower = old.casefold()
            if " from " in lower and not any(x in lower for x in (" to ", " for ")):
                if all(header in ("to", "destination") for header, _ in field_hits):
                    reasons.append("source_relation_conflicts_with_table_column")
            elif any(x in lower for x in (" plays for ", " played for ", " joined ", " moved to ", " signed for ")):
                if all(header in ("from", "origin") for header, _ in field_hits):
                    reasons.append("destination_relation_conflicts_with_table_column")
            elif " footballer for " in lower or " player for " in lower:
                if all(header in ("manager", "coach", "captain", "sponsor", "kit manufacturer")
                       for header, _ in field_hits):
                    reasons.append("player_club_relation_conflicts_with_table_column")
    return reasons


def build_plan(row, sentence_index, evidence_id, new_sentence, checks):
    old = row["source_sentences"][sentence_index]
    start, end, inserted = changed_span(old, new_sentence)
    return {"sentence_index": sentence_index, "evidence_id": evidence_id,
            "start": start, "end": end, "old_span": old[start:end],
            "new_span": inserted, "new_sentence": new_sentence,
            "checks": checks, "evidence": row["evidence_items"][evidence_id]}


def apply_plan(row, plan):
    if plan is None:
        return row["source"]
    sentences = row["source_sentences"].copy()
    index = plan["sentence_index"]
    if sentences[index][plan["start"]:plan["end"]] != plan["old_span"]:
        raise ValueError("plan does not match source")
    sentences[index] = plan["new_sentence"]
    return " ".join(sentences).strip()
