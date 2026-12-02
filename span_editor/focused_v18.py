"""V18 silver-target hard negatives for the V17 evidence-bound editor.

The prompt and output format are unchanged. A negative means that this marked
span cannot reproduce the annotated single edit under the cited evidence. It
is not a universal judgment that the sentence has no other possible update.
"""

import hashlib
import re

from span_editor.focused_v17 import prompt_messages, target_text
from span_editor.locator_v16 import (gold_reachable, gold_span,
                                     positive_reference, wrong_evidence)


WORDS = re.compile(r"\b\w+(?:[-’']\w+)*\b", re.UNICODE)
STOP = {"a", "an", "and", "as", "at", "by", "for", "from", "in",
        "is", "of", "on", "or", "the", "to", "was", "were", "with"}


def hard_negative_span(old, gold_sentence, gold_start, gold_end,
                       max_span_chars=80):
    """Choose a nearby, nonoverlapping word span that cannot render the target."""
    tokens = list(WORDS.finditer(old))
    proposals = []
    for i, first in enumerate(tokens):
        for width in (1, 2, 3):
            if i + width > len(tokens):
                break
            a, b = first.start(), tokens[i + width - 1].end()
            if b - a > max_span_chars or not (b <= gold_start or a >= gold_end):
                continue
            words = [t.group().casefold() for t in tokens[i:i + width]]
            if not any(len(w) > 2 and w not in STOP for w in words):
                continue
            if gold_reachable(old, gold_sentence, a, b):
                continue
            distance = gold_start - b if b <= gold_start else a - gold_end
            proposals.append((distance, abs((b - a) - (gold_end - gold_start)),
                              -width, a, b))
    if not proposals:
        return None
    *_, start, end = min(proposals)
    return start, end


def other_sentence_span(sentences, gold_index, max_span_chars=80):
    """Find a bounded content phrase in another sentence of a one-edit article."""
    for index, sentence in enumerate(sentences):
        if index == gold_index:
            continue
        tokens = list(WORDS.finditer(sentence))
        for i, token in enumerate(tokens):
            if len(token.group()) <= 2 or token.group().casefold() in STOP:
                continue
            end = tokens[min(i + 2, len(tokens) - 1)].end()
            if end - token.start() <= max_span_chars:
                return index, token.start(), end
    return None


def training_cases(edit, max_span_chars=80):
    span = gold_span(edit)
    if span is None:
        return []
    start, end, replacement = span
    if end - start > max_span_chars or len(replacement) > max_span_chars:
        return []
    sentence_index = edit.get("edit_index", edit.get("sentence_index"))
    source = {"source_sentences": edit["source_sentences"],
              "evidence_items": edit["evidence_items"]}
    refs = [i for i in dict.fromkeys(edit["reference_ids"][:2])
            if positive_reference(edit, i)]
    if not refs:
        return []
    evidence_id = refs[0]
    cases = [(prompt_messages(source, sentence_index, start, end, evidence_id),
              target_text(replacement), "positive")]

    # Multi-edit articles can contain another legitimate update, so only
    # one-edit articles supply a wrong-location negative.
    if not edit.get("multi_edit_article", False):
        old = source["source_sentences"][sentence_index]
        near = hard_negative_span(old, edit["replacement"], start, end,
                                  max_span_chars)
        other = other_sentence_span(source["source_sentences"], sentence_index,
                                    max_span_chars)
        options = []
        if near is not None:
            options.append(((sentence_index, *near), "same_sentence_wrong_span"))
        if other is not None:
            options.append((other, "wrong_sentence_span"))
        if options:
            # Deterministic balancing without using development outcomes.
            parity = hashlib.sha256(str(edit["id"]).encode()).digest()[0]
            chosen = options[parity % len(options)]
            (wrong_index, wrong_start, wrong_end), kind = chosen
            cases.append((prompt_messages(source, wrong_index, wrong_start,
                                          wrong_end, evidence_id),
                          target_text(None), kind))

    wrong = wrong_evidence(edit)
    if wrong is not None:
        cases.append((prompt_messages(source, sentence_index, start, end, wrong),
                      target_text(None), "older_wrong_evidence"))
    return cases
