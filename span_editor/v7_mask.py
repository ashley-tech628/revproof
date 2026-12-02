"""Source-aligned, multi-span T5 infilling without generated character offsets."""

import re

from span_editor.v6_plan import evidence_view, gold_plan


SENTINEL = "<extra_id_{}>"
_SPECIAL = re.compile(r"<extra_id_(\d+)>")


def snap_edits(old, new, token_offsets, max_spans=8):
    """Map silver edit operations to source-token spans, preserving exact text.

    Insertion-only edits attach to a neighbor, so every mask has a real source
    anchor. Overlapping snapped spans are merged before writing targets.
    """
    raw_tokens = [(a, b) for a, b in token_offsets if 0 <= a < b <= len(old)]
    # Fast tokenizers commonly omit a token's leading space from its offset.
    # Assign that space to the following token, matching inference masks.
    tokens = [(raw_tokens[i - 1][1] if i else a, b)
              for i, (a, b) in enumerate(raw_tokens)]
    if not tokens:
        raise ValueError("no source tokens")
    edits = gold_plan(old, new, 0)["edits"]
    if not edits:
        raise ValueError("unchanged sentence")
    expanded = []
    for edit in edits:
        start, end = edit["s"], edit["e"]
        hits = ([i for i, (a, b) in enumerate(tokens)
                 if a < end and b > start] if start < end else [])
        if start == end:
            containing = [i for i, (a, b) in enumerate(tokens) if a <= start <= b]
            before = [i for i, (_, b) in enumerate(tokens) if b <= start]
            after = [i for i, (a, _) in enumerate(tokens) if a >= start]
            hits = ([containing[-1]] if containing else
                    ([after[0]] if after else ([before[-1]] if before else [])))
        if not hits:
            raise ValueError("edit cannot be anchored to source tokens")
        left, right = min(tokens[hits[0]][0], start), max(tokens[hits[-1]][1], end)
        expanded.append((left, right, edit))
    groups = []
    for left, right, edit in expanded:
        if groups and left <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], right)
            groups[-1][2].append(edit)
        else:
            groups.append([left, right, [edit]])
    if len(groups) > max_spans:
        raise ValueError("too many masks")
    spans = []
    for left, right, members in groups:
        cursor, pieces = left, []
        for edit in members:
            if edit["s"] < cursor:
                raise ValueError("overlapping gold edits")
            pieces.extend((old[cursor:edit["s"]], edit["new"]))
            cursor = edit["e"]
        pieces.append(old[cursor:right])
        spans.append((left, right, "".join(pieces)))
    if apply_infills(old, [(a, b) for a, b, _ in spans],
                     [value for _, _, value in spans]) != new:
        raise ValueError("gold mask round-trip failed")
    return spans


def masked_sentence(old, spans):
    cursor, parts = 0, []
    for index, (start, end) in enumerate(spans):
        if not 0 <= cursor <= start < end <= len(old):
            raise ValueError("invalid or overlapping source mask")
        parts.extend((old[cursor:start], SENTINEL.format(index)))
        cursor = end
    parts.append(old[cursor:])
    return "".join(parts)


def infill_target(replacements):
    return "".join(SENTINEL.format(i) + value
                   for i, value in enumerate(replacements)) + SENTINEL.format(len(replacements))


def parse_infills(answer, count):
    """Parse T5's native sentinel output; reject missing or extra masks."""
    answer = answer.strip()
    if answer.startswith("<pad>"):
        answer = answer[5:]
    if answer.endswith("</s>"):
        answer = answer[:-4]
    matches = list(_SPECIAL.finditer(answer))
    if len(matches) != count + 1 or [int(m.group(1)) for m in matches] != list(range(count + 1)):
        raise ValueError("invalid sentinel sequence")
    if answer[:matches[0].start()].strip() or answer[matches[-1].end():].strip():
        raise ValueError("text outside sentinel sequence")
    return [answer[matches[i].end():matches[i + 1].start()]
            for i in range(count)]


def apply_infills(old, spans, replacements):
    if len(spans) != len(replacements):
        raise ValueError("mask/replacement count mismatch")
    cursor, parts = 0, []
    for (start, end), value in zip(spans, replacements):
        if not 0 <= cursor <= start < end <= len(old):
            raise ValueError("invalid or overlapping source mask")
        if not isinstance(value, str):
            raise ValueError("replacement must be text")
        parts.extend((old[cursor:start], value))
        cursor = end
    parts.append(old[cursor:])
    return "".join(parts)


def infill_prompt(old, evidence, spans):
    return ("Fill each numbered mask using only the evidence. Copy unrelated "
            "text exactly. If the evidence does not justify a change, fill "
            "the mask with its original text.\n"
            f"Old sentence: {old}\n"
            f"Masked sentence: {masked_sentence(old, spans)}\n"
            f"Evidence: {evidence_view(evidence)}\n"
            "Fill:")
