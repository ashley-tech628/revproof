"""Strict, source-preserving rendering for official FRUIT EDIT5 targets."""

import re
from collections import Counter

from fruit_data import normalize_fruit


SOURCE_MARKER = re.compile(r"\[(\d+)\]")
REFERENCE = re.compile(r"\((\d+)\)")
TOKEN = re.compile(r"\[(\d+)\]|\((\d+)\)")
NUMBER = re.compile(r"(?<!\w)\d[\d,./-]*\d|(?<!\w)\d")
EVIDENCE_MARKER = re.compile(r"(?:^|\s)\((\d+)\)\s+")


def source_sentences(inputs):
    source = inputs.split("[CONTEXT]", 1)[0].strip()
    markers = list(SOURCE_MARKER.finditer(source))
    if not markers or markers[0].start() or any(int(m.group(1)) != i for i, m in enumerate(markers)):
        raise ValueError("invalid source sentence markers")
    return [source[m.end():markers[i + 1].start() if i + 1 < len(markers) else len(source)].strip()
            for i, m in enumerate(markers)]


def evidence_items(inputs):
    if "[CONTEXT]" not in inputs:
        raise ValueError("missing evidence context")
    context = inputs.split("[CONTEXT]", 1)[1].strip()
    candidates = list(EVIDENCE_MARKER.finditer(context))
    if not candidates or candidates[0].group(1) != "0":
        raise ValueError("invalid evidence markers")
    markers = [candidates[0]]
    for marker in candidates[1:]:
        if int(markers[-1].group(1)) < int(marker.group(1)) <= 100:
            markers.append(marker)
    items = [""] * (int(markers[-1].group(1)) + 1)
    for i, marker in enumerate(markers):
        items[int(marker.group(1))] = context[
            marker.end():markers[i + 1].start() if i + 1 < len(markers) else len(context)].strip()
    if any(not items[int(marker.group(1))] for marker in markers):
        raise ValueError("empty evidence item")
    return items


def parse_edit5(inputs, answer, check_numbers=True, require_reference=True):
    """Return rendered article and audit details, or a rejection reason.

    The checks are mechanical. Passing them does not establish factual support.
    """
    sentences = source_sentences(inputs)
    evidence = evidence_items(inputs)
    parts, edits, pending_refs = [], [], []
    last_copy = -1
    cursor = 0

    def flush(fragment):
        content = fragment.strip()
        if not content:
            return None if not pending_refs else "reference_without_edit"
        if not pending_refs and require_reference:
            return "edit_without_reference"
        if check_numbers and pending_refs:
            cited = " ".join(evidence[i] for i in pending_refs)
            old_text = " ".join(sentences)
            new_numbers = Counter(NUMBER.findall(content)) - Counter(NUMBER.findall(old_text))
            if any(number not in cited for number in new_numbers):
                return "new_number_absent_from_cited_evidence"
        parts.append(content)
        edits.append({"text": content, "references": list(pending_refs)})
        pending_refs.clear()
        return None

    for token in TOKEN.finditer(answer):
        # A parenthesized year or quantity inside prose is not an evidence
        # marker. The older generic regex stripped these from silver targets.
        if token.group(2) is not None and int(token.group(2)) >= len(evidence):
            if not answer[cursor:token.start()].strip():
                return None, {"reason": "invalid_evidence_reference", "edits": edits}
            continue
        fragment = answer[cursor:token.start()]
        if token.group(1) is not None:
            problem = flush(fragment)
            if problem:
                return None, {"reason": problem, "edits": edits}
            index = int(token.group(1))
            if index >= len(sentences) or index <= last_copy:
                return None, {"reason": "invalid_copy_order", "edits": edits}
            parts.append(sentences[index])
            last_copy = index
        else:
            if fragment.strip():
                problem = flush(fragment)
                if problem:
                    return None, {"reason": problem, "edits": edits}
            index = int(token.group(2))
            if not evidence[index]:
                return None, {"reason": "invalid_evidence_reference", "edits": edits}
            pending_refs.append(index)
        cursor = token.end()
    problem = flush(answer[cursor:])
    if problem:
        return None, {"reason": problem, "edits": edits}
    if not parts:
        return None, {"reason": "empty_output", "edits": edits}
    full = re.sub(r"\s+", " ", " ".join(parts)).strip()
    return full, {"reason": None, "edits": edits, "copied": last_copy >= 0}


def validate_training_row(row):
    if row.get("source_dataset") != "FRUIT-WIKI" or row.get("split") not in ("train", "dev"):
        return "wrong_dataset_or_split"
    try:
        source, gold = normalize_fruit(row["input"], row["target"])
        _, audit = parse_edit5(row["input"], row["target"], check_numbers=False)
    except (KeyError, TypeError, ValueError):
        return "malformed_official_row"
    if source != row.get("source") or gold != row.get("gold"):
        return "reconstruction_mismatch"
    return audit["reason"]
