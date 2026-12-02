"""Typed, copy-constrained single-span plans for the V9 FRUIT pilot.

Only the training target builder sees a gold revision. All inference helpers
receive source text, an evidence item and predicted character offsets.
Mechanical validation establishes provenance and surface consistency, not
semantic entailment of a whole sentence.
"""

import re

from span_editor.v4_plan import format_evidence


NUMBER = re.compile(r"(?<!\w)\d+(?:[.,/–-]\d+)*(?!\w)")
NAME = re.compile(r"(?<!\w)[A-ZÀ-ÖØ-Þ][\w'’.-]*(?:\s+[A-ZÀ-ÖØ-Þ][\w'’.-]*){0,3}")
PLACEHOLDER = re.compile(r"\{V(\d+)\}")
WORD = re.compile(r"\w+", re.UNICODE)
STOP = {"The", "A", "An", "In", "On", "At", "For", "By", "From", "To", "Of"}


def table_cells(item):
    """Yield (row, column, value); malformed tables yield no cells."""
    if "[HEADER]" not in item or "[ROW]" not in item:
        return []
    header, rest = item.split("[HEADER]", 1)[1].split("[ROW]", 1)
    names = [part.strip() for part in header.split("[COL]")]
    if names and not names[0]:
        names.pop(0)
    if names and names[0].lower().startswith("bgcolor="):
        names.pop(0)
    rows = rest.split("[ROW]")
    cells = []
    for row_id, text in enumerate(rows):
        values = [part.strip() for part in text.split("[COL]")]
        if values and not values[0]:
            values.pop(0)
        if len(names) != len(values):
            return []
        cells.extend((row_id, name, value) for name, value in zip(names, values)
                     if name and value)
    return cells


def evidence_slots(item, max_slots=24):
    """Stable candidate values, each with its evidence field provenance."""
    cells = table_cells(item)
    if "[HEADER]" in item and "[ROW]" in item and not cells:
        return []
    sources = [(row, col, value) for row, col, value in cells] if cells else [
        (None, "prose", item)]
    found, seen = [], set()
    for row, column, value in sources:
        chunks = []
        if cells and 1 <= len(value) <= 70 and "[" not in value:
            chunks.append(value)
        chunks.extend(match.group() for match in NUMBER.finditer(value))
        chunks.extend(match.group() for match in NAME.finditer(value)
                      if match.group() not in STOP)
        for text in chunks:
            text = text.strip(" ,;:()")
            if not text or len(text) > 80:
                continue
            key = (row, column, text)
            if key in seen:
                continue
            seen.add(key)
            found.append({"id": len(found), "row": row, "column": column,
                          "value": text})
            if len(found) == max_slots:
                return found
    return found


def gold_template(new_span, old_span, slots):
    """Replace one unambiguous novel value with a typed copy marker."""
    possible = []
    for slot in slots:
        value = slot["value"]
        if value.casefold() in old_span.casefold():
            continue
        for match in re.finditer(re.escape(value), new_span, re.IGNORECASE):
            a, b = match.span()
            if (a and new_span[a - 1].isalnum()) or (b < len(new_span) and new_span[b].isalnum()):
                continue
            possible.append((len(value), a, b, slot))
    if not possible:
        return "EDIT: " + new_span, None
    novel_numbers = set(NUMBER.findall(new_span)) - set(NUMBER.findall(old_span))
    if novel_numbers:
        numeric = [candidate for candidate in possible
                   if candidate[3]["value"] in novel_numbers]
        if numeric:
            possible = numeric
    possible.sort(key=lambda item: (-item[0], item[1], item[3]["id"]))
    _, a, b, chosen = possible[0]
    if any(other[1:3] == (a, b) and other[3]["value"] == chosen["value"]
           and (other[3]["row"], other[3]["column"]) !=
           (chosen["row"], chosen["column"]) for other in possible):
        return "EDIT: " + new_span, None
    return "EDIT: " + new_span[:a] + "{V" + str(chosen["id"]) + "}" + new_span[b:], chosen


def prompt(source_sentences, sentence_index, start, end, evidence_id,
           evidence_item, slots):
    old = source_sentences[sentence_index]
    if not 0 <= start < end <= len(old):
        raise ValueError("invalid predicted source span")
    slot_lines = [f"V{s['id']} | row={s['row'] if s['row'] is not None else 'text'} "
                  f"| column={s['column']} | value={s['value']}" for s in slots]
    return ("Replace only the removed text if this evidence supports a correction. "
            "Return KEEP or EDIT: followed by a short replacement. "
            "For names and numbers, use a listed {Vn} marker so the value is copied "
            "from its evidence field. Do not copy from another field.\n"
            f"Previous: {source_sentences[sentence_index - 1] if sentence_index else '(none)'}\n"
            f"Old: {old[:start]}<MASK>{old[end:]}\nRemoved: {old[start:end]}\n"
            f"Next: {source_sentences[sentence_index + 1] if sentence_index + 1 < len(source_sentences) else '(none)'}\n"
            f"Evidence ({evidence_id}): {format_evidence(evidence_item)}\n"
            "Copy slots:\n" + ("\n".join(slot_lines) if slot_lines else "(none)") +
            "\nAnswer:")


def realize(answer, slots, old_span, evidence_item, max_chars=100):
    """Parse a bounded edit, resolve one copy marker and reject surface errors."""
    answer = (answer or "").strip()
    if answer == "KEEP":
        return None, None, "keep"
    if not answer.startswith("EDIT: ") or "\n" in answer:
        return None, None, "invalid_format"
    template = answer[6:].strip()
    if not template or len(template) > max_chars + 12:
        return None, None, "empty_or_long"
    matches = list(PLACEHOLDER.finditer(template))
    if re.search(r"(?<!\{)\bV\d+\b", template):
        return None, None, "invalid_copy_marker"
    if len(matches) > 1 or ("{" in template or "}" in template) and len(matches) != 1:
        return None, None, "invalid_copy_marker"
    slot = None
    if matches:
        if template.count("{") != 1 or template.count("}") != 1:
            return None, None, "invalid_copy_marker"
        slot_id = int(matches[0].group(1))
        if slot_id >= len(slots):
            return None, None, "unknown_slot"
        slot = slots[slot_id]
        phrase = template[:matches[0].start()] + slot["value"] + template[matches[0].end():]
        if slot["value"] not in evidence_item:
            return None, None, "slot_not_in_evidence"
    else:
        phrase = template
    if not phrase or len(phrase) > max_chars or phrase == old_span:
        return None, slot, "empty_long_or_unchanged"
    evidence_numbers = set(NUMBER.findall(evidence_item))
    old_numbers = set(NUMBER.findall(old_span))
    phrase_numbers = set(NUMBER.findall(phrase))
    if not phrase_numbers.issubset(evidence_numbers | old_numbers):
        return None, slot, "new_number_absent_from_evidence"
    if phrase_numbers - old_numbers and (slot is None or
                                         not (phrase_numbers - old_numbers).issubset(
                                             set(NUMBER.findall(slot["value"])))):
        return None, slot, "new_number_not_copied_from_field"
    evidence_words = {word.casefold() for word in WORD.findall(evidence_item)}
    old_words = {word.casefold() for word in WORD.findall(old_span)}
    new_names = {word.casefold() for match in NAME.finditer(phrase)
                 for word in WORD.findall(match.group()) if match.group() not in STOP}
    if not new_names.issubset(evidence_words | old_words):
        return None, slot, "new_name_absent_from_evidence"
    return phrase, slot, None


def render(row, sentence_index, start, end, phrase):
    """Apply one span edit; source outside the span is copied exactly."""
    if phrase is None:
        return row["source"]
    sentences = list(row["source_sentences"])
    old = sentences[sentence_index]
    if not 0 <= start < end <= len(old):
        raise ValueError("invalid span")
    sentences[sentence_index] = old[:start] + phrase + old[end:]
    from fruit_local import collapse
    return collapse(" ".join(sentences))
