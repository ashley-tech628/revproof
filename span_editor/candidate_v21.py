"""Training targets for locator-proposed, reconstructable edits."""

from span_editor.focused_v17 import prompt_messages, target_text
from span_editor.focused_v19 import replacement_for_window
from span_editor.locator_v16 import gold_span, positive_reference, wrong_evidence


def training_cases(edit, proposals, max_proposals=3, max_span_chars=80):
    """Keep gold supervision and add distinct positive train-time proposals.

    Silver labels are used only here, never in the inference candidate pool.
    Unreachable proposals are skipped rather than incorrectly labelled KEEP.
    """
    gold = gold_span(edit)
    if gold is None:
        return []
    index = edit.get("edit_index", edit.get("sentence_index"))
    old = edit["source_sentences"][index]
    new = edit["replacement"]
    refs = [i for i in dict.fromkeys(edit["reference_ids"])
            if 0 <= i < len(edit["evidence_items"]) and positive_reference(edit, i)]
    if not refs:
        return []
    source = {"source_sentences": edit["source_sentences"],
              "evidence_items": edit["evidence_items"]}
    windows = [(index, gold[0], gold[1], refs[0], "gold_positive")]
    seen = {(index, gold[0], gold[1], refs[0])}
    for proposal in proposals:
        if len(windows) > max_proposals:
            break
        try:
            sentence = int(proposal["sentence_index"])
            start = int(proposal["start"])
            end = int(proposal["end"])
            evidence = int(proposal["evidence_id"])
        except (KeyError, ValueError, TypeError):
            continue
        key = (sentence, start, end, evidence)
        if key in seen or sentence != index or evidence not in refs:
            continue
        replacement = replacement_for_window(old, new, start, end, max_span_chars)
        if replacement is None:
            continue
        seen.add(key)
        windows.append((sentence, start, end, evidence, "proposal_positive"))
    result = []
    for sentence, start, end, evidence, kind in windows:
        replacement = replacement_for_window(old, new, start, end, max_span_chars)
        if replacement is not None:
            result.append((prompt_messages(source, sentence, start, end, evidence),
                           target_text(replacement), kind))
    wrong = wrong_evidence(edit)
    if result and wrong is not None:
        result.append((prompt_messages(source, index, gold[0], gold[1], wrong),
                       target_text(None), "older_wrong_evidence"))
    return result
