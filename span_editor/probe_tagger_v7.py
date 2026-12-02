"""Cheap seen-data span-recall probe before training the large infiller."""

import argparse
import json
from pathlib import Path

from span_editor.common import sha256, write_json
from span_editor.evaluate_v7 import predict_spans
from span_editor.v4_data import load
from span_editor.v7_data import gold_spans


def covers(predicted, gold):
    return all(any(a <= position < b for a, b in predicted)
               for start, end in gold for position in range(start, end))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--candidate-predictions", type=Path, required=True)
    parser.add_argument("--tagger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    if args.threshold is None:
        calibration_path = args.tagger.parent / "calibration.json"
        args.threshold = (json.loads(calibration_path.read_text(encoding="utf-8"))[
            "selected_threshold"] if calibration_path.is_file() else 0.5)
    if not 0 < args.threshold < 1:
        parser.error("threshold must be between 0 and 1")
    training = json.loads((args.tagger.parent / "protocol.json").read_text(encoding="utf-8"))
    digest = sha256(args.data)
    if (training.get("role") != "v7_multispan_evidence_tagger" or
            training["dev_sha256"] != digest or
            training["tagger_code_sha256"] != sha256(
                Path(__file__).with_name("tagger_v7.py"))):
        parser.error("tagger/data/code mismatch")
    earlier = [json.loads(line) for line in args.candidate_predictions.open(encoding="utf-8")
               if line.strip()]
    summary = json.loads((args.candidate_predictions.parent / "summary.json").read_text(
        encoding="utf-8"))
    if summary.get("role") != "seen_dev_v4_checkpoint_diagnostic" or summary["dev_sha256"] != digest:
        parser.error("probe requires previously inspected V4 pairs")
    dev = {r["id"]: r for r in load(args.data, "dev")}
    if any(r["id"] not in dev or r["source"] != dev[r["id"]]["source"] for r in earlier):
        parser.error("candidate/data mismatch")
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    tokenizer = AutoTokenizer.from_pretrained(args.tagger)
    model = AutoModelForTokenClassification.from_pretrained(args.tagger).eval().to("cuda")
    records = []
    for n, prior in enumerate(earlier, 1):
        row = dev[prior["id"]]
        try:
            oracle = gold_spans(row, tokenizer, training["max_spans"])
            gold = [(a, b) for a, b, _ in oracle]
        except ValueError:
            gold = []
        proposals = []
        for pair in prior["ranked_pairs"]:
            index, evidence_id = pair["sentence_index"], pair["evidence_id"]
            spans, reason = predict_spans(
                model, tokenizer, row["source_sentences"][index],
                row["evidence_items"][evidence_id], torch,
                training["max_length"], args.threshold, training["max_spans"])
            proposals.append({"sentence_index": index, "evidence_id": evidence_id,
                              "spans": spans, "reason": reason,
                              "gold_span_covered": bool(gold) and index == row["edit_index"]
                              and covers(spans, gold),
                              "gold_mask_exact": bool(gold) and index == row["edit_index"]
                              and spans == gold})
        relevant = [p for p in proposals if p["sentence_index"] == row["edit_index"]
                    and p["evidence_id"] in row["reference_ids"]]
        records.append({"id": row["id"], "numeric": bool(row["new_numbers"]),
                        "gold_spans": gold, "proposals": proposals,
                        "reference_retrieved": bool(relevant),
                        "gold_covered_with_reference": any(
                            p["gold_span_covered"] for p in relevant)})
        print(f"TAGGER V7 PROBE: {n}/{len(earlier)}", flush=True)
    report = {"role": "seen_v7_tagger_recall_diagnostic", "n": len(records),
              "threshold": args.threshold,
              "representable": sum(bool(r["gold_spans"]) for r in records),
              "reference_retrieved": sum(r["reference_retrieved"] for r in records),
              "correct_sentence_proposed": sum(any(
                  p["spans"] and p["sentence_index"] == dev[r["id"]]["edit_index"]
                  for p in r["proposals"]) for r in records),
              "gold_covered_any_pair": sum(any(p["gold_span_covered"]
                                               for p in r["proposals"]) for r in records),
              "gold_covered_with_reference": sum(
                  r["gold_covered_with_reference"] for r in records),
              "exact_gold_masks_any_pair": sum(any(p["gold_mask_exact"]
                                                   for p in r["proposals"]) for r in records),
              "numeric_n": sum(r["numeric"] for r in records),
              "numeric_gold_covered_with_reference": sum(
                  r["numeric"] and r["gold_covered_with_reference"] for r in records),
              "warning": "Seen gold locations are used only for scoring this probe."}
    write_json(args.output, {"summary": report, "rows": records})
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
