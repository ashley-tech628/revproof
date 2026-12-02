"""Copy-preserving edit windows for evidence-conditioned FRUIT infilling.

Gold text is used only to construct training targets. At inference, windows
are expanded around previously predicted locations without reading gold text.
"""

import hashlib

from fruit_span import prompt as span_prompt
from span_editor.full_edits_v10 import STOP
from span_editor.v4_plan import _NUMBER, _WORD


def _word_char(char):
    return char.isalnum() or char in "_'’–-"


def minimal_window(old, new):
    """Return a contiguous source replacement that exactly reconstructs new."""
    if not old or not new or old == new:
        return None
    start = 0
    while start < min(len(old), len(new)) and old[start] == new[start]:
        start += 1
    suffix = 0
    while (suffix < min(len(old) - start, len(new) - start) and
           old[len(old) - suffix - 1] == new[len(new) - suffix - 1]):
        suffix += 1
    end = len(old) - suffix
    replacement = new[start:len(new) - suffix if suffix else len(new)]
    if start == end:
        if end < len(old):
            replacement += old[end]
            end += 1
        else:
            start -= 1
            replacement = old[start] + replacement
    left, right = start, end
    while left and left < len(old) and _word_char(old[left - 1]) and _word_char(old[left]):
        left -= 1
    while right < len(old) and right and _word_char(old[right - 1]) and _word_char(old[right]):
        right += 1
    replacement = old[left:start] + replacement + old[end:right]
    if not 0 <= left < right <= len(old) or old[:left] + replacement + old[right:] != new:
        raise ValueError("failed to derive exact source edit")
    return left, right, replacement


def expand_window(old, start, end, radius):
    """Expand predicted or gold offsets to nearby word boundaries."""
    if not 0 <= start < end <= len(old) or radius < 0:
        raise ValueError("invalid edit window")
    left = max(0, start - radius)
    right = min(len(old), end + radius)
    while left and left < len(old) and _word_char(old[left - 1]) and _word_char(old[left]):
        left -= 1
    while right < len(old) and right and _word_char(old[right - 1]) and _word_char(old[right]):
        right += 1
    return left, right


def restore_boundary_whitespace(old_span, generated):
    """Recover source boundary spaces lost by generation's final strip()."""
    if not generated:
        return generated
    left = len(old_span) - len(old_span.lstrip())
    right = len(old_span) - len(old_span.rstrip())
    return old_span[:left] + generated.strip() + (old_span[-right:] if right else "")


def training_windows(old, new, broad_radius):
    minimal = minimal_window(old, new)
    if minimal is None:
        return []
    start, end, phrase = minimal
    result = [(start, end, phrase)]
    left, right = expand_window(old, start, end, broad_radius)
    if (left, right) != (start, end):
        expanded = old[left:start] + phrase + old[end:right]
        if old[:left] + expanded + old[right:] != new:
            raise ValueError("expanded window does not reconstruct target")
        result.append((left, right, expanded))
    return result


def choose_evidence(row):
    """Choose one cited item whose surface values cover the new number(s)."""
    old, new = row["old"], row["replacement"]
    novel_numbers = set(_NUMBER.findall(new)) - set(_NUMBER.findall(old))
    novel_words = ({w.casefold() for w in _WORD.findall(new)} -
                   {w.casefold() for w in _WORD.findall(old)}) - STOP
    choices = []
    for evidence_id in row["reference_ids"]:
        item = row["evidence_items"][evidence_id]
        if novel_numbers and not novel_numbers.issubset(set(_NUMBER.findall(item))):
            continue
        words = {w.casefold() for w in _WORD.findall(item.replace("_", " "))}
        if not novel_numbers and novel_words and not novel_words & words:
            continue
        score = 3 * len(novel_numbers) + len(novel_words & words)
        choices.append((-score, evidence_id))
    return min(choices)[1] if choices else None


def training_prompt(row, start, end, evidence_id):
    sentences = row["source_sentences"]
    index = row["sentence_index"]
    draft = {"old": sentences[index],
             "previous": sentences[index - 1] if index else "",
             "next": sentences[index + 1] if index + 1 < len(sentences) else "",
             "evidence": f"({evidence_id}) {row['evidence_items'][evidence_id]}"}
    return span_prompt(draft, start, end)


def inference_prompt(source, sentence_index, evidence_id, start, end):
    sentences = source["source_sentences"]
    draft = {"old": sentences[sentence_index],
             "previous": sentences[sentence_index - 1] if sentence_index else "",
             "next": sentences[sentence_index + 1]
             if sentence_index + 1 < len(sentences) else "",
             "evidence": f"({evidence_id}) {source['evidence_items'][evidence_id]}"}
    return span_prompt(draft, start, end)


def broad_radius_for(row):
    digest = hashlib.sha256(f"{row['id']}:{row['sentence_index']}".encode()).digest()
    return 40 if digest[0] % 2 == 0 else 80
