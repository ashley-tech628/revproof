"""Posthoc error decomposition for frozen V28 and V29b candidates; no GPU."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate_t5gemma_v29 import locations, read_jsonl
from span_editor.locator_v16 import gold_span
from span_editor.probe_candidates_v24 import inspect
from span_editor.validate_locator_v25 import select_frozen_rows


def classify(row, v28, v29b, qwen):
    gold = row["gold"]
    if gold in v29b["qwen_candidates"]:
        kind = "covered_by_qwen"
    elif any(t["full"] == gold for t in v29b["t5_trials"]):
        kind = "new_t5_success"
    else:
        tested = inspect(row, locations(qwen, v28))
        if tested["joint_reachable"]:
            kind = "generation_failure_at_tested_location"
        elif v28["coverage"]["joint_reachable"]:
            kind = "reachable_pool_location_not_tested"
        else:
            kind = "missing_from_locator_pool"
    return kind


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "inspected_predictions", "qwen_predictions",
                 "v28_predictions", "v29b_predictions", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = ap.parse_args()
    frozen = select_frozen_rows(args.data, args.split, args.inspected_predictions)
    qwen = read_jsonl(args.qwen_predictions)
    v28 = read_jsonl(args.v28_predictions)
    v29b = read_jsonl(args.v29b_predictions)
    n = len(v29b)
    if not 1 <= n <= 100 or len(qwen) != 300 or len(v28) != 100:
        ap.error("expected frozen 300 Qwen, 100 V28 and 1..100 V29b rows")
    if any(frozen[i]["id"] != qwen[i]["id"] or
           frozen[i]["id"] != v28[i]["id"] or
           frozen[i]["id"] != v29b[i]["id"] or
           frozen[i]["source"] != v29b[i]["source"] or
           frozen[i]["gold"] != v29b[i]["gold"]
           for i in range(n)):
        ap.error("prediction files are not paired")
    kinds, rows = Counter(), []
    for row, old, multi, trained in zip(frozen[:n], qwen, v28, v29b):
        kind = classify(row, multi, trained, old)
        kinds[kind] += 1
        if kind in {"covered_by_qwen", "new_t5_success"}:
            continue
        span = gold_span(row)
        target = row["new_span"] if span else ""
        tested = inspect(row, locations(old, multi))
        phrases = list(dict.fromkeys(t["phrase"] for t in trained["t5_trials"]
                                     if t["phrase"]))
        rows.append({"id": row["id"], "failure_type": kind,
                     "pool_reason": multi["coverage"]["reason"],
                     "tested_reason": tested["reason"],
                     "numeric": bool(multi["coverage"]["numeric"]),
                     "gold_old_span": row["old"][span[0]:span[1]] if span else "",
                     "gold_new_span": target,
                     "old_sentence": row["old"],
                     "gold_sentence": row["replacement"],
                     "evaluated_locations": locations(old, multi),
                     "qwen_first_full": trained["qwen_full"],
                     "t5_phrases": phrases[:12],
                     "gold_cited_evidence": [row["evidence_items"][j][:500]
                                             for j in row["reference_ids"][:2]]})
    report = {"role": "v29b_frozen_posthoc_failure_audit",
              "n": n, "counts": dict(kinds),
              "missed": len(rows),
              "numeric_missed": sum(x["numeric"] for x in rows),
              "source_sha256": {name: sha256(path) for name, path in
                                (("v28", args.v28_predictions),
                                 ("v29b", args.v29b_predictions),
                                 ("qwen", args.qwen_predictions))},
              "warning": "Uses silver gold only after inference to diagnose errors; not an achieved model score."}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.output / "misses.jsonl").open("w", encoding="utf-8") as stream:
        for item in rows:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (args.output / "review.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fields = ("id", "failure_type", "pool_reason", "tested_reason", "numeric",
                  "gold_old_span", "gold_new_span", "old_sentence", "gold_sentence",
                  "qwen_first_full", "t5_phrases", "gold_cited_evidence")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in rows:
            writer.writerow({key: json.dumps(item[key], ensure_ascii=False)
                             if isinstance(item[key], list) else item[key]
                             for key in fields})
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
