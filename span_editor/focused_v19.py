"""Train V17's replacement format on equivalent, reconstructable span boundaries.

Every positive is checked by an exact source-to-target splice.  Development
labels are never used to choose a training window or an inference candidate.
"""

import hashlib
import re

from span_editor.focused_v17 import prompt_messages, target_text
from span_editor.locator_v16 import (gold_reachable, gold_span,
                                     positive_reference, wrong_evidence)
from span_editor.window_v11 import minimal_window


WORDS = re.compile(r"\b\w+(?:[-’']\w+)*\b", re.UNICODE)


def replacement_for_window(old, new, start, end, max_chars=80):
    """Return the unique replacement for an exact splice, when it is bounded."""
    if not gold_reachable(old, new, start, end):
        return None
    suffix_len = len(old) - end
    replacement = new[start:len(new) - suffix_len if suffix_len else len(new)]
    if (not replacement or len(replacement) > max_chars or
            end - start > max_chars or replacement == old[start:end] or
            old[:start] + replacement + old[end:] != new):
        return None
    return replacement


def equivalent_windows(old, new, gold, max_chars=80, max_variants=2,
                       key=""):
    """Gold window plus nearby token-boundary alternatives in a stable order."""
    if max_variants < 1:
        raise ValueError("max_variants must be positive")
    a, b, _ = gold
    original = replacement_for_window(old, new, a, b, max_chars)
    if original is None:
        return []
    result = [(a, b, original)]
    starts = sorted({m.start() for m in WORDS.finditer(old)
                     if max(0, a - 40) <= m.start() < a}, reverse=True)
    ends = sorted({m.end() for m in WORDS.finditer(old)
                   if b < m.end() <= min(len(old), b + 40)})
    # V2/V16 often proposes a wider span on one side. Keep this distribution
    # without multiplying each article into dozens of nearly identical rows.
    proposals = []
    minimal = minimal_window(old, new)
    if minimal is not None and (minimal[0], minimal[1]) != (a, b):
        proposals.append((minimal[0], minimal[1]))
    if starts:
        proposals.append((starts[0], b))
    if ends:
        proposals.append((a, ends[0]))
    if starts and ends:
        proposals.append((starts[0], ends[0]))
    valid, seen = [], {(a, b)}
    for left, right in proposals:
        if (left, right) in seen:
            continue
        seen.add((left, right))
        replacement = replacement_for_window(old, new, left, right, max_chars)
        if replacement is not None:
            valid.append((left, right, replacement))
    if valid:
        offset = hashlib.sha256(str(key).encode("utf-8")).digest()[0] % len(valid)
        valid = valid[offset:] + valid[:offset]
    return result + valid[:max_variants - 1]


def training_cases(edit, max_span_chars=80, max_variants=2):
    gold = gold_span(edit)
    if gold is None:
        return []
    index = edit.get("edit_index", edit.get("sentence_index"))
    source = {"source_sentences": edit["source_sentences"],
              "evidence_items": edit["evidence_items"]}
    refs = [i for i in dict.fromkeys(edit["reference_ids"][:2])
            if positive_reference(edit, i)]
    if not refs:
        return []
    old = source["source_sentences"][index]
    windows = equivalent_windows(old, edit["replacement"], gold,
                                 max_span_chars, max_variants,
                                 f"{edit['id']}:{index}")
    cases = [(prompt_messages(source, index, a, b, refs[0]),
              target_text(replacement), "gold_positive" if i == 0 else "boundary_positive")
             for i, (a, b, replacement) in enumerate(windows)]
    # Retain V17's scarce temporal-evidence negatives; V18's much denser
    # wrong-location null targets over-taught abstention on the pilot.
    wrong = wrong_evidence(edit)
    if windows and wrong is not None:
        a, b, _ = windows[0]
        cases.append((prompt_messages(source, index, a, b, wrong),
                      target_text(None), "older_wrong_evidence"))
    return cases
