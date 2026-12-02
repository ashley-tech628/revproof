"""Shared train-only labels and cross-fitted evidence for the V7 pipeline."""

from collections import Counter
import json

from span_editor.common import ranked, sha256
from span_editor.v4_data import load
from span_editor.v4_plan import validate_edit
from span_editor.v7_mask import snap_edits


def training_rows(train_path, dev_path, selector_run, max_rows):
    rows = ranked(load(train_path, "train"))[:max_rows]
    dev = load(dev_path, "dev")
    if {r["id"] for r in rows} & {r["id"] for r in dev}:
        raise ValueError("train/development ID overlap")
    protocol_path = selector_run / "protocol.json"
    oof_path = selector_run / "oof_predictions.jsonl"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (protocol.get("role") != "crossfit_sentence_evidence_selector_v4" or
            protocol["train_sha256"] != sha256(train_path) or
            protocol["dev_sha256"] != sha256(dev_path) or
            protocol["selected_train_ids"][:len(rows)] != [r["id"] for r in rows]):
        raise ValueError("cross-fitted selector/data mismatch")
    oof = {record["id"]: record for record in
           (json.loads(line) for line in oof_path.open(encoding="utf-8"))}
    if not {r["id"] for r in rows}.issubset(oof):
        raise ValueError("missing cross-fitted rows")
    return rows, oof, protocol_path, oof_path


def cited_oof_pair(row, prediction):
    return next((p for p in prediction["pairs"]
                 if p["sentence_index"] == row["edit_index"] and
                 p["evidence_id"] in row["reference_ids"]), None)


def other_sentence_pair(row, prediction):
    return next((p for p in prediction["pairs"]
                 if p["sentence_index"] != row["edit_index"]), None)


def wrong_oof_evidence(row, prediction):
    """Conservative same-sentence negative from a retrieved distractor."""
    for pair in prediction["pairs"]:
        if (pair["sentence_index"] != row["edit_index"] or
                pair["evidence_id"] in row["reference_ids"]):
            continue
        evidence = row["evidence_items"][pair["evidence_id"]]
        checks = validate_edit(row["old"], row["replacement"], evidence)
        if ("new_number_absent_from_evidence" in checks or
                "new_named_word_absent_from_evidence" in checks):
            return pair["evidence_id"]
    return None


def gold_spans(row, tokenizer, max_spans):
    encoded = tokenizer(row["old"], add_special_tokens=False,
                        return_offsets_mapping=True)
    return snap_edits(row["old"], row["replacement"],
                      encoded["offset_mapping"], max_spans)


def coverage(rows, oof, tokenizer, max_spans):
    counts = Counter()
    for n, row in enumerate(rows, 1):
        counts["rows"] += 1
        counts["numeric_rows"] += bool(row["new_numbers"])
        pair = cited_oof_pair(row, oof[row["id"]])
        if pair is None:
            counts["no_cited_oof_pair"] += 1
            continue
        counts["cited_oof_pair"] += 1
        try:
            spans = gold_spans(row, tokenizer, max_spans)
        except ValueError:
            counts["unrepresentable"] += 1
            continue
        counts["representable"] += 1
        counts["numeric_representable"] += bool(row["new_numbers"])
        counts[f"spans_{len(spans)}"] += 1
        if n == 1 or n % 1000 == 0 or n == len(rows):
            print(f"V7 COVERAGE: {n}/{len(rows)} {dict(counts)}", flush=True)
    return dict(counts)
