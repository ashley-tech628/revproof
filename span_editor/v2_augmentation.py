"""Deterministic training augmentation for copy-constrained editing.

These functions construct supervision; they do not infer a gold field at
evaluation time. Field-value matches are weak labels and must be audited.
"""
import re

from span_editor.v4_plan import table_fields
from span_editor.window_v11 import minimal_window, expand_window
from fruit_span import prompt as span_prompt


def short_expanded_windows(old, new, radii=(0, 5, 10)):
    """Produce small expanded windows with exact source reconstruction."""
    minimal = minimal_window(old, new)
    if minimal is None:
        return []
    a, b, replacement = minimal
    result = []
    seen = set()
    for radius in radii:
        if radius < 0:
            raise ValueError('radius must be nonnegative')
        left, right = expand_window(old, a, b, radius)
        if (left, right) in seen:
            continue
        seen.add((left, right))
        target = old[left:a] + replacement + old[b:right]
        if old[:left] + target + old[right:] != new:
            raise ValueError('window fails reconstruction')
        result.append((left, right, target))
    return result


def serialize_fields(item):
    """Expose header/value pairings when table structure is unambiguous."""
    fields = table_fields(item)
    if not fields or any(not key or not value for key, value in fields):
        return item
    title = item.split('[HEADER]', 1)[0].strip()
    return '\n'.join([title] + [f'{key}: {value}' for key, value in fields])


def field_candidates(item, target):
    """Identify unique exact-value field positives and same-row negatives."""
    fields = table_fields(item)
    normalized = lambda x: ' '.join(re.findall(r'\w+', x.casefold()))
    goal = normalized(target)
    if not goal:
        return []
    hits = [i for i, (_, value) in enumerate(fields) if normalized(value) == goal]
    if len(hits) != 1:
        return []
    # Equal-valued columns cannot be safely labelled as negatives.
    return [{'header': name, 'value': value, 'label': int(i == hits[0])}
            for i, (name, value) in enumerate(fields)
            if name and value and (i == hits[0] or normalized(value) != goal)]


def editor_prompt(source, index, evidence_id, start, end):
    """Serialize evidence identically during training and inference."""
    sentences = source['source_sentences']
    evidence = serialize_fields(source['evidence_items'][evidence_id])
    row = {'old': sentences[index],
           'previous': sentences[index - 1] if index else '',
           'next': sentences[index + 1] if index + 1 < len(sentences) else '',
           'evidence': f'({evidence_id}) {evidence}'}
    return span_prompt(row, start, end)
