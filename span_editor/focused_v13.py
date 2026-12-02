"""Shared single-candidate, evidence-conditioned Qwen14 edit format."""

import hashlib
import json
import re

from span_editor.evaluate_qwen14_span import build_messages, candidate_view
from span_editor.v2_augmentation import short_expanded_windows


WORD = re.compile(r"[\w]+", re.UNICODE)
STOP = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "is",
        "of", "on", "or", "the", "to", "was", "were", "with", "who"}


def focused_messages(row, view):
    messages = build_messages(row, [view], "boundary")
    messages[0]["content"] += (
        " There is exactly one candidate. Preserve every old fact outside its "
        "replacement. When the evidence changes a club, keep its correct league, "
        "loan status, date, role, and other qualifiers if they belong to the "
        "same fact. Do not copy a nearby person's value. If this candidate's "
        "evidence does not support a correction, return null and an empty string.")
    return messages


def answer(phrase):
    return json.dumps({"candidate": 0 if phrase is not None else None,
                       "replacement": phrase or ""}, ensure_ascii=False,
                      separators=(",", ":"))


def view_for(row, sentence_index, start, end, evidence_ids):
    if not evidence_ids:
        return None
    candidate = {"sentence_index": sentence_index, "start": start, "end": end,
                 "evidence_id": evidence_ids[0],
                 "infiller_evidence_ids": evidence_ids[:3], "phrase": ""}
    return candidate_view(row, {"candidates": [candidate]}, 1)[0]


def spans_for_training(row, kind):
    if kind == "v2":
        return [(row["span_start"], row["span_end"], row["new_span"])]
    if kind == "v10":
        return short_expanded_windows(row["old"], row["replacement"], radii=(0, 5))
    raise ValueError("unknown training source")


def choose_distractor(row, sentence_index, positive_ids, oof_pairs=()):
    """Prefer a genuinely out-of-fold wrong reference for the same sentence."""
    candidates = [pair["evidence_id"] for pair in oof_pairs
                  if pair["sentence_index"] == sentence_index
                  and pair["evidence_id"] not in positive_ids]
    source = "oof" if candidates else "same_article"
    if not candidates:
        candidates = [i for i, value in enumerate(row["evidence_items"])
                      if value and i not in positive_ids]
    if not candidates:
        return None, None
    key = hashlib.sha256(f"{row['id']}:{sentence_index}".encode()).digest()
    return candidates[int.from_bytes(key[:4], "big") % len(candidates)], source


def safe_negative(old_span, target_phrase, evidence):
    """Avoid labeling a seemingly relevant but uncited item as a negative."""
    novel = {word.casefold() for word in WORD.findall(target_phrase)
             if len(word) > 2 and word.casefold() not in STOP} - {
                 word.casefold() for word in WORD.findall(old_span)}
    if not novel:
        return False
    shown = {word.casefold() for word in WORD.findall(evidence.replace("_", " "))}
    return not (novel & shown)


def training_cases(row, kind, oof_pairs=(), max_span_chars=160):
    """Yield positives plus conservative wrong-evidence abstention examples."""
    refs = list(dict.fromkeys(row["reference_ids"][:3]))
    if not refs:
        return []
    sentence_index = row["edit_index"] if kind == "v2" else row["sentence_index"]
    sentence = row["source_sentences"][sentence_index]
    cases = []
    wrong_id, wrong_origin = choose_distractor(row, sentence_index, refs, oof_pairs)
    for variant, (start, end, phrase) in enumerate(spans_for_training(row, kind)):
        if (not 0 <= start < end <= len(sentence) or not phrase or
                len(phrase) > max_span_chars or end - start > max_span_chars):
            continue
        evidence_ids = refs.copy()
        if wrong_id is not None and variant == 0 and len(refs) < 3:
            evidence_ids = refs[:2] + [wrong_id]
        view = view_for(row, sentence_index, start, end, evidence_ids)
        if view is None or sentence[:start] + phrase + sentence[end:] != row["replacement"]:
            continue
        cases.append((view, phrase, "positive_with_oof_distractor"
                      if wrong_id is not None and wrong_origin == "oof" and
                      variant == 0 and len(refs) < 3
                      else "positive"))
        if (variant == 0 and wrong_id is not None and
                safe_negative(view["old_span"], phrase,
                              row["evidence_items"][wrong_id])):
            negative = view_for(row, sentence_index, start, end, [wrong_id])
            cases.append((negative, None, "negative_" + wrong_origin))
    return cases
