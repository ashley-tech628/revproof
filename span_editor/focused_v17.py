"""Evidence-bound short replacement format shared by V17 train and inference."""

import json
import re

from span_editor.locator_v16 import gold_span, positive_reference, wrong_evidence
from span_editor.v2_augmentation import serialize_fields


MODEL = "Qwen/Qwen3-8B"
SYSTEM = (
    "You edit one marked span in an old article using one newer evidence item. "
    "Return exactly one JSON object: {\"replacement\":\"short text\"}. "
    "Keep the rest of the sentence unchanged. Preserve names, dates, units, "
    "and qualifiers unless the evidence changes them. If the evidence does not "
    "justify changing the marked span, return {\"replacement\":null}. "
    "Do not include an explanation."
)


def prompt_messages(source, sentence_index, start, end, evidence_id):
    """Read only deployment fields; never serialize silver labels."""
    sentences = source["source_sentences"]
    items = source["evidence_items"]
    if not (0 <= sentence_index < len(sentences) and
            0 <= evidence_id < len(items) and items[evidence_id] and
            0 <= start < end <= len(sentences[sentence_index])):
        raise ValueError("invalid sentence, evidence, or span")
    old = sentences[sentence_index]
    body = (
        f"Previous sentence: {sentences[sentence_index - 1] if sentence_index else '(none)'}\n"
        f"Old sentence: {old[:start]}<edit>{old[start:end]}</edit>{old[end:]}\n"
        f"Next sentence: {sentences[sentence_index + 1] if sentence_index + 1 < len(sentences) else '(none)'}\n"
        f"New evidence: {serialize_fields(items[evidence_id])}"
    )
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": body}]


def target_text(replacement):
    return json.dumps({"replacement": replacement}, ensure_ascii=False,
                      separators=(",", ":"))


def parse_answer(text, old_span, max_chars=80):
    """Accept only bounded JSON; no evidence heuristic changes the metric."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return None, "invalid_json"
    if not isinstance(value, dict) or set(value) != {"replacement"}:
        return None, "invalid_schema"
    phrase = value["replacement"]
    if phrase is None:
        return None, "keep"
    if not isinstance(phrase, str) or not phrase or len(phrase) > max_chars or "\n" in phrase:
        return None, "invalid_replacement"
    if phrase == old_span:
        return None, "unchanged"
    return phrase, "valid"


def training_cases(edit, max_span_chars=80):
    span = gold_span(edit)
    if span is None:
        return []
    start, end, replacement = span
    if end - start > max_span_chars or len(replacement) > max_span_chars:
        return []
    index = edit.get("edit_index", edit.get("sentence_index"))
    source = {"source_sentences": edit["source_sentences"],
              "evidence_items": edit["evidence_items"]}
    refs = [i for i in dict.fromkeys(edit["reference_ids"][:2])
            if positive_reference(edit, i)]
    if not refs:
        return []
    # One positive per edit keeps long, multiply cited articles from dominating.
    cases = [(prompt_messages(source, index, start, end, refs[0]),
              target_text(replacement), "positive")]
    wrong = wrong_evidence(edit)
    if wrong is not None:
        cases.append((prompt_messages(source, index, start, end, wrong),
                      target_text(None), "older_wrong_evidence"))
    return cases
