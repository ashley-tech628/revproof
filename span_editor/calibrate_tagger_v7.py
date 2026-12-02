"""Choose tagger threshold from held-out training IDs, never development IDs."""

from span_editor.tagger_v7 import encode_pair, predicted_spans
from span_editor.v7_data import (cited_oof_pair, gold_spans,
                                 other_sentence_pair, wrong_oof_evidence)


def _scored(model, tokenizer, sentence, evidence, max_length, torch,
            gold=None):
    encoded = encode_pair(tokenizer, sentence, evidence, max_length, gold)
    if encoded is None:
        return None
    fields, offsets, source = encoded
    inputs = {key: torch.tensor([fields[key]], device=next(model.parameters()).device)
              for key in ("input_ids", "attention_mask") if key in fields}
    with torch.inference_mode():
        logits = model(**inputs).logits[0]
    probabilities = torch.softmax(logits.float(), dim=-1)[:, 1].tolist()
    return probabilities, offsets, source, fields.get("labels")


def _covers(predicted, gold):
    return all(any(a <= position < b for a, b in predicted)
               for start, end in gold for position in range(start, end))


def calibrate(model, tokenizer, rows, oof, max_length, max_spans, torch):
    thresholds = [round(x / 100, 2) for x in range(30, 96, 5)]
    stats = {threshold: {"tp": 0, "fp": 0, "fn": 0,
                         "gold_covered": 0, "exact_masks": 0,
                         "numeric_gold_covered": 0,
                         "false_edit_distractors": 0} for threshold in thresholds}
    positive_rows = negative_pairs = numeric_rows = 0
    model.eval()
    for row in rows:
        cited = cited_oof_pair(row, oof[row["id"]])
        if cited is None:
            continue
        try:
            gold = [(a, b) for a, b, _ in gold_spans(row, tokenizer, max_spans)]
        except ValueError:
            continue
        positive = _scored(model, tokenizer, row["old"],
                           row["evidence_items"][cited["evidence_id"]],
                           max_length, torch, gold)
        if positive is None:
            continue
        positive_rows += 1
        numeric_rows += bool(row["new_numbers"])
        wrong_id = wrong_oof_evidence(row, oof[row["id"]])
        if wrong_id is not None:
            negative = _scored(model, tokenizer, row["old"],
                               row["evidence_items"][wrong_id],
                               max_length, torch, [])
        else:
            other = other_sentence_pair(row, oof[row["id"]])
            negative = (_scored(model, tokenizer,
                                row["source_sentences"][other["sentence_index"]],
                                row["evidence_items"][other["evidence_id"]],
                                max_length, torch, []) if other else None)
        negative_pairs += negative is not None
        for threshold in thresholds:
            item = stats[threshold]
            for scored, is_distractor in ((positive, False), (negative, True)):
                if scored is None:
                    continue
                probs, offsets, source, labels = scored
                for index in source:
                    predicted = probs[index] >= threshold
                    actual = labels[index] == 1
                    item["tp"] += predicted and actual
                    item["fp"] += predicted and not actual
                    item["fn"] += not predicted and actual
                spans = predicted_spans(
                    torch.tensor([[1 - p, p] for p in probs]).log(),
                    offsets, source, threshold, max_spans)
                if is_distractor:
                    item["false_edit_distractors"] += bool(spans)
                else:
                    covered = _covers(spans, gold)
                    item["gold_covered"] += covered
                    item["exact_masks"] += spans == gold
                    item["numeric_gold_covered"] += covered and bool(row["new_numbers"])
    if positive_rows < 100:
        raise ValueError("too few held-out positive rows for threshold calibration")
    for threshold, item in stats.items():
        denominator = 2 * item["tp"] + item["fp"] + item["fn"]
        item["edit_token_f1"] = 2 * item["tp"] / denominator if denominator else 0.0
    selected = max(thresholds, key=lambda x: (
        stats[x]["edit_token_f1"], stats[x]["exact_masks"],
        stats[x]["gold_covered"], -stats[x]["fp"], x))
    return {"role": "held_train_tagger_threshold_v7",
            "held_positive_rows": positive_rows, "held_numeric_rows": numeric_rows,
            "held_negative_pairs": negative_pairs,
            "selected_threshold": selected,
            "thresholds": {str(x): stats[x] for x in thresholds},
            "warning": "Threshold selected from held-out training IDs; this is not a development result."}
