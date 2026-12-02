"""Evidence-conditioned BIO-free token mask for multiple sentence edits."""

from span_editor.v6_plan import evidence_view


def encode_pair(tokenizer, sentence, evidence, max_length=512, gold_spans=None):
    """Keep the entire source sentence; truncate evidence only."""
    try:
        encoded = tokenizer(sentence, evidence_view(evidence),
                            truncation="only_second", max_length=max_length,
                            return_offsets_mapping=True)
    except Exception as exc:
        if isinstance(exc, ValueError) or "sequence to truncate too short" in str(exc).lower():
            return None
        raise
    sequence = encoded.sequence_ids()
    offsets = encoded.pop("offset_mapping")
    source = [i for i, (side, (a, b)) in enumerate(zip(sequence, offsets))
              if side == 0 and b > a]
    if not source or offsets[source[-1]][1] < len(sentence.rstrip()):
        return None
    if gold_spans is not None:
        labels = [-100] * len(offsets)
        for i in source:
            a, b = offsets[i]
            labels[i] = int(any(a < end and b > start for start, end in gold_spans))
        if gold_spans and not any(label == 1 for label in labels):
            return None
        encoded["labels"] = labels
    return encoded, offsets, source


def predicted_spans(logits, offsets, source, threshold=0.5,
                    max_spans=8, max_span_chars=180):
    """Group consecutive positive source tokens into nonoverlapping masks."""
    import torch
    probabilities = torch.softmax(logits.float(), dim=-1)[:, 1]
    groups = []
    preceding_end = {index: offsets[source[pos - 1]][1] if pos else offsets[index][0]
                     for pos, index in enumerate(source)}
    for index in source:
        if float(probabilities[index]) < threshold:
            continue
        start, end = preceding_end[index], offsets[index][1]
        if groups and index == groups[-1][2] + 1:
            groups[-1][1] = end
            groups[-1][2] = index
        else:
            groups.append([start, end, index])
    spans = [(start, end) for start, end, _ in groups]
    if len(spans) > max_spans or any(end - start > max_span_chars for start, end in spans):
        return []
    return spans
