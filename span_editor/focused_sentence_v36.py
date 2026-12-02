"""V36: generate one complete replacement sentence from a marked old span.

Only source sentences, a chosen location, and evidence enter the prompt.  The
silver replacement and citation IDs are training/evaluation metadata.
"""

from span_editor.table_alignment_v36 import align_table_row


SYSTEM = (
    "Revise exactly one encyclopedia sentence using the newer evidence. "
    "The <suspect> span locates an old fact; other clauses in that sentence may "
    "also be outdated. Remove old team, league, loan, date, or other relations "
    "when the evidence and revised fact require it. Preserve supported facts "
    "and the sentence style. Output only one complete revised sentence, with "
    "no citation, explanation, markup, or extra sentence."
)


def evidence_block(item, evidence_id):
    aligned = align_table_row(item)
    lines = [f"Evidence item ({evidence_id}), verbatim: {item}"]
    if aligned["status"] == "aligned":
        lines.append("Aligned table row (formatting aid; verify the relation):")
        if aligned.get("title"):
            lines.append(f"Table title: {aligned['title']}")
        lines.extend(f"{field['header']}: {field['value']}"
                     for field in aligned["fields"])
    return "\n".join(lines)


def prompt_messages(source, location):
    sentences = source["source_sentences"]
    items = source["evidence_items"]
    index = location["sentence_index"]
    start, end = location["start"], location["end"]
    evidence_id = location["evidence_id"]
    if not (0 <= index < len(sentences) and 0 <= evidence_id < len(items)
            and items[evidence_id] and 0 <= start < end <= len(sentences[index])):
        raise ValueError("invalid sentence, evidence, or suspect span")
    old = sentences[index]
    body = (
        f"Previous sentence: {sentences[index-1] if index else '(none)'}\n"
        f"Old sentence: {old[:start]}<suspect>{old[start:end]}</suspect>{old[end:]}\n"
        f"Next sentence: {sentences[index+1] if index+1 < len(sentences) else '(none)'}\n"
        f"{evidence_block(items[evidence_id], evidence_id)}"
    )
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": body}]


def parse_sentence(raw, old, max_chars=650):
    if not isinstance(raw, str):
        return None, "invalid_output"
    sentence = raw.strip()
    if sentence.startswith("```") or "\n" in sentence or "<suspect>" in sentence:
        return None, "invalid_format"
    if (not sentence or len(sentence) > max_chars or
            len(sentence) > max(2 * len(old) + 80, 160) or
            sentence.casefold().startswith(("revised sentence:", "answer:"))):
        return None, "invalid_length"
    if sentence == old:
        return None, "unchanged"
    return sentence, "valid"
