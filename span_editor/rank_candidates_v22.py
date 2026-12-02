"""Silver-supervised ranking of proposed (sentence, span, evidence) edits.

Only the training labeler reads a target edit. Inference text is assembled
from the old article and one evidence item.
"""

import hashlib
import json

from span_editor.focused_v19 import replacement_for_window
from span_editor.v2_augmentation import serialize_fields


def source_hash(row):
    payload = json.dumps([row["source_sentences"], row["evidence_items"]],
                         ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def candidate_key(candidate):
    return tuple(int(candidate[name]) for name in
                 ("sentence_index", "start", "end", "evidence_id"))


def candidate_text(source, candidate):
    sentence_index, start, end, evidence_id = candidate_key(candidate)
    sentences, items = source["source_sentences"], source["evidence_items"]
    if not (0 <= sentence_index < len(sentences) and
            0 <= evidence_id < len(items) and items[evidence_id] and
            0 <= start < end <= len(sentences[sentence_index])):
        raise ValueError("candidate indices are outside the old article")
    sentence = sentences[sentence_index]
    marked = sentence[:start] + " [EDIT] " + sentence[start:end] + " [/EDIT] " + sentence[end:]
    return "Old sentence: " + marked, "New evidence: " + serialize_fields(items[evidence_id])


def silver_reachable(edit, candidate):
    """One cited span can reproduce this one silver target; not factual truth."""
    sentence_index, start, end, evidence_id = candidate_key(candidate)
    target_index = edit.get("edit_index", edit.get("sentence_index"))
    if (sentence_index != target_index or
            evidence_id not in edit["reference_ids"]):
        return False
    old = edit["source_sentences"][target_index]
    return replacement_for_window(old, edit["replacement"], start, end, 80) is not None


def trainable_negative(edit, candidate):
    """Avoid declaring plausible uncited or other-edit candidates false."""
    sentence_index, start, end, evidence_id = candidate_key(candidate)
    target_index = edit.get("edit_index", edit.get("sentence_index"))
    if sentence_index != target_index:
        return not edit.get("multi_edit_article", False)
    old = edit["source_sentences"][target_index]
    if (evidence_id not in edit["reference_ids"] and
            replacement_for_window(old, edit["replacement"], start, end, 80)
            is not None):
        return False
    return True


def rank_candidates(source, candidates, model, tokenizer, torch, max_length=384):
    """Return candidates in descending learned score, preserving stable ties."""
    if not candidates:
        return []
    left, right = zip(*(candidate_text(source, item) for item in candidates))
    device = next(model.parameters()).device
    model.eval()
    scores = []
    for offset in range(0, len(candidates), 16):
        fields = tokenizer(list(left[offset:offset + 16]),
                           list(right[offset:offset + 16]), padding=True,
                           truncation=True, max_length=max_length,
                           return_tensors="pt")
        with torch.inference_mode():
            logits = model(**{key: value.to(device) for key, value in fields.items()}).logits
        scores.extend(torch.softmax(logits.float(), dim=-1)[:, 1].tolist())
    return [{**candidates[i], "v22_score": scores[i]}
            for i in sorted(range(len(candidates)), key=lambda i: (-scores[i], i))]
