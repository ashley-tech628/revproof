"""Inference-only candidate construction and train-only fusion supervision.

No gold field is read by inference_candidate or rank_text. Silver targets are
used solely by training_groups and the evaluation script's posthoc metrics.
"""

import json
import re

from fruit_local import collapse
from span_editor.v2_augmentation import serialize_fields


VALUE = re.compile(r"(?<!\w)(?:\d[\d,]*(?:\.\d+)?(?:%|th|st|nd|rd)?(?:\s+(?:million|billion|km|kg|years?))?|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})(?!\w)")
WORDS = re.compile(r"[A-Za-z0-9]+")


def norm(text):
    return " ".join(WORDS.findall(text.casefold()))


def candidate(row, location, phrase, branch):
    """Apply exactly one bounded edit to a deployment row."""
    if not location or not isinstance(phrase, str) or not phrase or len(phrase) > 80 or "\n" in phrase:
        return None
    i, a, b, e = (location[k] for k in ("sentence_index", "start", "end", "evidence_id"))
    sentences, items = row["source_sentences"], row["evidence_items"]
    if not (isinstance(i, int) and isinstance(a, int) and isinstance(b, int) and
            isinstance(e, int) and 0 <= i < len(sentences) and
            0 <= e < len(items) and items[e] and 0 <= a < b <= len(sentences[i])):
        return None
    old = sentences[i]
    if phrase == old[a:b]:
        return None
    revised = old[:a] + phrase + old[b:]
    full = collapse(" ".join([*sentences[:i], revised, *sentences[i + 1:]]))
    if full == row["source"]:
        return None
    return {"branch": branch, "sentence_index": i, "start": a, "end": b,
            "evidence_id": e, "phrase": phrase, "replacement": revised,
            "full": full}


def selected_location(qwen):
    raw = qwen.get("selected_candidate")
    if not raw:
        return None
    return {k: raw[k] for k in ("sentence_index", "start", "end", "evidence_id")}


def t5_prompt(row, location):
    i, a, b, e = (location[k] for k in ("sentence_index", "start", "end", "evidence_id"))
    old = row["source_sentences"][i]
    return ("Replace only the marked span using the newer evidence. Output only "
            "the replacement phrase, without explanation. Preserve other text.\n"
            f"Old sentence: {old[:a]}<edit>{old[a:b]}</edit>{old[b:]}\n"
            f"Evidence: {serialize_fields(row['evidence_items'][e])}\n"
            "Replacement phrase:")


def parse_t5(text, old, start, end):
    text = text.strip().strip('`').strip()
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            text = obj["replacement"]
        except (ValueError, KeyError, TypeError):
            return None
    if not isinstance(text, str):
        return None
    text = re.sub(r"^(?:Replacement(?: phrase)?|Answer)\s*:\s*", "", text, flags=re.I).strip()
    if text.startswith(old[:start]) and text.endswith(old[end:]):
        text = text[len(old[:start]):len(text) - len(old[end:]) if old[end:] else len(text)]
    return text if text and text != old[start:end] and len(text) <= 80 and "\n" not in text else None


def copy_phrases(row, location, limit=2):
    """Rank literal evidence values without seeing a reference target."""
    i, a, b, e = (location[k] for k in ("sentence_index", "start", "end", "evidence_id"))
    old = row["source_sentences"][i]
    item = serialize_fields(row["evidence_items"][e])
    context = set(WORDS.findall((old[:a] + " " + old[b:]).casefold()))
    values = []
    for match in VALUE.finditer(item):
        value = match.group().strip()
        if len(value) < 2 or len(value) > 80 or norm(value) == norm(old[a:b]):
            continue
        # A local evidence window rewards the same relation/subject as the old sentence.
        window = item[max(0, match.start() - 70):min(len(item), match.end() + 70)]
        overlap = len(context & set(WORDS.findall(window.casefold())))
        numeric = bool(re.search(r"\d", old[a:b])) == bool(re.search(r"\d", value))
        score = overlap + 2 * numeric - 0.03 * len(value)
        values.append((score, value))
    values.sort(key=lambda x: (-x[0], x[1]))
    out, seen = [], set()
    for _, value in values:
        key = norm(value)
        if key not in seen:
            seen.add(key)
            out.append(value)
        if len(out) == limit:
            break
    return out


def rank_text(row, c):
    """The cross-encoder jointly sees source, evidence, and realized edit."""
    i, a, b, e = (c[k] for k in ("sentence_index", "start", "end", "evidence_id"))
    old = row["source_sentences"][i]
    item = serialize_fields(row["evidence_items"][e])
    pos = item.casefold().find(c["phrase"].casefold())
    evidence = (item[max(0, pos - 250):pos + len(c["phrase"]) + 250]
                if pos >= 0 else item[:550])
    return (f"Target sentence: {old[max(0, a-100):a]}<edit>{old[a:b]}</edit>{old[b:min(len(old), b+100)]}\n"
            f"Proposed sentence: {c['replacement'][:250]}\n"
            f"Proposed replacement: {c['phrase']}\n"
            f"New evidence: {evidence}\n"
            f"Old article context: {row['source'][:160]}")


def train_group(row):
    """One silver positive and three hard negatives from a train article."""
    refs = [e for e in row["reference_ids"] if row["evidence_items"][e]]
    if not refs or not row["new_span"] or len(row["new_span"]) > 80:
        return None
    loc = {"sentence_index": row["edit_index"], "start": row["span_start"],
           "end": row["span_end"], "evidence_id": refs[0]}
    good = candidate(row, loc, row["new_span"], "positive")
    if not good or good["full"] != row["gold"]:
        return None
    negatives = []
    for phrase in copy_phrases(row, loc, limit=6):
        wrong = candidate(row, loc, phrase, "copy_distractor")
        if wrong and wrong["full"] != row["gold"]:
            negatives.append(wrong)
    # Truncation and duplicated boundaries match common generator failures.
    new = row["new_span"]
    if len(new.split()) > 1:
        wrong = candidate(row, loc, " ".join(new.split()[:-1]), "missing_qualifier")
        if wrong and wrong["full"] != row["gold"]:
            negatives.append(wrong)
    wrong = candidate(row, loc, row["old"][loc["start"]:loc["end"]] + " " + new,
                      "duplicated_boundary")
    if wrong and wrong["full"] != row["gold"]:
        negatives.append(wrong)
    if not negatives:
        return None
    unique = {c["full"]: c for c in negatives}
    return [good, *list(unique.values())[:3]]
