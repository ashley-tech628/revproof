"""Expanded, reference-conditioned span supervision for the V16 pilot.

Only training rows expose silver offsets and cited references. Inference views
contain source sentences and evidence items only.
"""

import re

from span_editor.v2_augmentation import serialize_fields, short_expanded_windows


WORD = re.compile(r"\w+", re.UNICODE)
NUMBER = re.compile(r"(?<!\w)\d[\d,./–-]*")
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
STOP = {"a", "an", "and", "as", "at", "by", "for", "from", "in",
        "is", "of", "on", "or", "the", "to", "was", "were", "with",
        "which", "who"}


def novel_words(old, new):
    before = {x.casefold() for x in WORD.findall(old)}
    return {x.casefold() for x in WORD.findall(new)
            if len(x) > 2 and x.casefold() not in STOP} - before


def positive_reference(edit, index):
    """Require a cited item to contain some of the changed surface content."""
    if index not in edit["reference_ids"]:
        return False
    item = edit["evidence_items"][index]
    before = edit["old"]
    after = edit["replacement"]
    new_numbers = set(NUMBER.findall(after)) - set(NUMBER.findall(before))
    if not new_numbers.issubset(set(NUMBER.findall(item))):
        return False
    words = novel_words(before, after)
    evidence = {x.casefold() for x in WORD.findall(item.replace("_", " "))}
    return bool(words & evidence) or bool(new_numbers)


def gold_span(edit):
    """Extract one reconstructable old span; empty insertions are excluded."""
    if "span_start" in edit:
        a, b, new = edit["span_start"], edit["span_end"], edit["new_span"]
        old = edit["source_sentences"][edit["edit_index"]]
        replacement = edit["replacement"]
    else:
        old, replacement = edit["old"], edit["replacement"]
        windows = short_expanded_windows(old, replacement, radii=(5,))
        if not windows:
            return None
        a, b, new = windows[0]
    if not (0 <= a < b <= len(old) and
            old[:a] + new + old[b:] == replacement):
        return None
    return a, b, new


def training_view(edit, evidence_index, span=None):
    sentence_index = edit.get("edit_index", edit.get("sentence_index"))
    view = {"id": edit["id"], "source_sentences": edit["source_sentences"],
            "edit_index": sentence_index,
            "evidence": serialize_fields(edit["evidence_items"][evidence_index])}
    if span is not None:
        view["span_start"], view["span_end"] = span[:2]
    return view


def wrong_evidence(edit):
    """Return an older same-subject item as a temporal hard negative.

    The absence of novel words and older date form only a silver-target label.
    They do not prove that the other item supports no different update.
    """
    words = novel_words(edit["old"], edit["replacement"])
    if not words:
        return None
    def year(item):
        match = YEAR.search(item[:150])
        return int(match.group()) if match else None
    positive = [edit["evidence_items"][i] for i in edit["reference_ids"]
                if positive_reference(edit, i)]
    newer_years = [value for item in positive if (value := year(item)) is not None]
    if not newer_years:
        return None
    newest = max(newer_years)
    old_names = {x.casefold() for x in WORD.findall(edit["old"])
                 if len(x) >= 5 and x[0].isupper()}
    cited_words = {x.casefold() for item in positive for x in WORD.findall(item)}
    shared_names = old_names & cited_words
    if not shared_names:
        return None
    for index, item in enumerate(edit["evidence_items"]):
        if index in edit["reference_ids"] or not item:
            continue
        old_year = year(item)
        if old_year is None or old_year + 2 > newest:
            continue
        present = {x.casefold() for x in WORD.findall(item.replace("_", " "))}
        if shared_names & present and not words & present:
            return index
    return None


def gold_reachable(old_sentence, gold_sentence, start, end):
    """Can one replacement at these boundaries produce the silver sentence?"""
    return (0 <= start < end <= len(old_sentence) and
            gold_sentence.startswith(old_sentence[:start]) and
            gold_sentence.endswith(old_sentence[end:]) and
            len(gold_sentence) > len(old_sentence[:start]) +
            len(old_sentence[end:]))
