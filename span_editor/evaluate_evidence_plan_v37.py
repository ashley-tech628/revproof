"""CPU-only, frozen paired test of an evidence-planned Qwen revision branch.

The proposal sees only the original article, its evidence, and a previously
saved Qwen prediction. Silver targets are loaded only for post-inference scores.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate import edit_content_f1, reconstruct_at
from span_editor.evaluate_v2 import inference_view
from span_editor.evidence_plan_v37 import revise_sentence
from span_editor.validate_locator_v25 import select_frozen_rows


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def propose(source, baseline):
    """Use deployment fields only; return full output and review metadata."""
    original = baseline["predicted"]
    full = original["full"]
    candidate = baseline.get("selected_candidate")
    if candidate is None:
        return full, {"status": "abstain", "reason": "no_selected_candidate"}, "", ""
    sid = candidate["sentence_index"]
    eid = candidate["evidence_id"]
    if (not isinstance(sid, int) or not 0 <= sid < len(source["source_sentences"]) or
            not isinstance(eid, int) or not 0 <= eid < len(source["evidence_items"]) or
            original["sentence_index"] != sid):
        raise ValueError("baseline candidate has inconsistent sentence or evidence IDs")
    old = source["source_sentences"][sid]
    evidence = source["evidence_items"][eid]
    generated = original["replacement"]
    if reconstruct_at(source, sid, generated) != full:
        raise ValueError("baseline full text does not match its selected sentence")
    revised, meta = revise_sentence(old, generated, evidence)
    if meta["status"] != "revised":
        return full, meta, old, evidence
    selected = reconstruct_at(source, sid, revised)
    if selected == full:
        raise ValueError("revision did not change the baseline")
    return selected, {**meta, "selected_replacement": revised}, old, evidence


def paired_summary(records):
    n = len(records)
    return {"n": n,
            "baseline_exact": sum(x["baseline_exact"] for x in records),
            "selected_exact": sum(x["selected_exact"] for x in records),
            "paired_gains": sum(x["selected_exact"] and not x["baseline_exact"] for x in records),
            "paired_losses": sum(x["baseline_exact"] and not x["selected_exact"] for x in records),
            "changed": sum(x["baseline_full"] != x["selected_full"] for x in records),
            "mean_edit_f1": {
                "baseline": sum(x["baseline_edit_f1"] for x in records) / n,
                "selected": sum(x["selected_edit_f1"] for x in records) / n},
            "statuses": dict(Counter(x["revision"]["status"] for x in records)),
            "reasons": dict(Counter(x["revision"].get("reason", "revised") for x in records))}


def evaluate(rows, baselines):
    proposals = []
    for row, base in zip(rows, baselines):
        if row["id"] != base["id"] or row["source"] != base["source"]:
            raise ValueError("frozen baseline and development row disagree")
        source = inference_view(row)
        selected, meta, old, evidence = propose(source, base)
        proposals.append((base, selected, meta, old, evidence))
    # Label access begins only after every proposal has been fixed.
    records = []
    for row, (base, selected, meta, old, evidence) in zip(rows, proposals):
        baseline_full = base["predicted"]["full"]
        records.append({"id": row["id"], "old_sentence": old,
                        "evidence": evidence,
                        "baseline_replacement": base["predicted"]["replacement"],
                        "selected_replacement": meta.get("selected_replacement",
                                                         base["predicted"]["replacement"]),
                        "baseline_full": baseline_full, "selected_full": selected,
                        "revision": meta,
                        "baseline_exact": baseline_full == row["gold"],
                        "selected_exact": selected == row["gold"],
                        "baseline_edit_f1": edit_content_f1(row["source"], baseline_full, row["gold"]),
                        "selected_edit_f1": edit_content_f1(row["source"], selected, row["gold"]),
                        "silver_replacement": row["replacement"]})
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "inspected_predictions", "baseline_predictions", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--start", type=int, default=130, help="Zero-based frozen validation offset")
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()
    if (args.start != 130 or args.limit != 100):
        ap.error("V37 uses the preregistered frozen development rows 131-230")
    rows = select_frozen_rows(args.data, args.split, args.inspected_predictions)
    baseline_protocol_file = args.baseline_predictions.with_name("protocol.json")
    if not baseline_protocol_file.is_file():
        ap.error("baseline protocol.json is missing")
    baseline_protocol = json.loads(baseline_protocol_file.read_text(encoding="utf-8"))
    if (baseline_protocol.get("role") != "frozen_development_qwen14_v21_validation300" or
            baseline_protocol.get("ids") != [row["id"] for row in rows] or
            baseline_protocol.get("split_sha256") != sha256(args.split) or
            baseline_protocol.get("inspected_predictions_sha256") != sha256(args.inspected_predictions)):
        ap.error("baseline protocol disagrees with the frozen split")
    saved = read_jsonl(args.baseline_predictions)
    if len(saved) != 300 or [x["id"] for x in saved] != [row["id"] for row in rows]:
        ap.error("baseline predictions do not cover the 300 frozen articles in order")
    protocol = {"role": "v37_frozen_evidence_plan_pilot",
                "frozen_rows_1_based": [131, 230],
                "ids": [row["id"] for row in rows[130:230]],
                "source_sha256": {str(path): sha256(path) for path in
                                  (args.data, args.split, args.inspected_predictions,
                                   args.baseline_predictions, baseline_protocol_file)},
                "code_sha256": {path.name: sha256(path) for path in
                                (Path(__file__), Path(__file__).with_name("evidence_plan_v37.py"))},
                "selection_policy": "retain baseline except deterministic transfer-table stale-clause deletion"}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        ap.error("output directory contains a different V37 protocol")
    protocol_file.write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    records = evaluate(rows[130:230], saved[130:230])
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for i, item in enumerate(records, 1):
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"V37 {i}/{len(records)} status={item['revision']['status']} "
                  f"baseline={item['baseline_exact']} selected={item['selected_exact']}", flush=True)
    summary = {"role": protocol["role"], "frozen_rows_1_based": [131, 230],
               **paired_summary(records),
               "warning": "Frozen development silver exact match is not factual support. Manually review every revision."}
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    columns = ("id", "old_sentence", "evidence", "baseline_replacement",
               "selected_replacement", "silver_replacement", "baseline_exact",
               "selected_exact", "baseline_edit_f1", "selected_edit_f1", "revision")
    with (args.output / "manual_review.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for item in records:
            if item["revision"]["status"] == "revised":
                writer.writerow({key: json.dumps(item[key], ensure_ascii=False)
                                 if key == "revision" else item[key] for key in columns})
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
