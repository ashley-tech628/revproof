"""Paired silver candidate coverage for old V16 and matched-short V25."""

import argparse
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate_focused_v17 import candidate_pool
from span_editor.probe_candidates_v24 import inspect, summarize
from span_editor.v2_data import load


def read(path, count):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()][:count]


def paired_coverage(rows, v2, old, new, budget):
    old_results, new_results = [], []
    for x, y, z in zip(v2, old, new):
        row = rows[x["id"]]
        old_results.append(inspect(row, candidate_pool(x, y, budget, first="v2")))
        new_results.append(inspect(row, candidate_pool(x, z, budget, first="v2")))
    gains = [a["id"] for a, b in zip(new_results, old_results)
             if a["joint_reachable"] and not b["joint_reachable"]]
    losses = [a["id"] for a, b in zip(new_results, old_results)
              if b["joint_reachable"] and not a["joint_reachable"]]
    return {"old_reachable": sum(x["joint_reachable"] for x in old_results),
            "new_reachable": sum(x["joint_reachable"] for x in new_results),
            "gains": gains, "losses": losses,
            "old_diagnosis": summarize(old_results),
            "new_diagnosis": summarize(new_results)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "v2_predictions", "old_v16_predictions",
                 "new_v25_predictions", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=100)
    args = ap.parse_args()
    rows = {row["id"]: row for row in load(args.data, "dev")}
    v2 = read(args.v2_predictions, args.max_rows)
    old = read(args.old_v16_predictions, args.max_rows)
    new = read(args.new_v25_predictions, args.max_rows)
    if not v2 or len(v2) != len(old) or len(old) != len(new):
        ap.error("paired predictions are incomplete")
    if len({x["id"] for x in v2}) != len(v2):
        ap.error("duplicate article IDs")
    for x, y, z in zip(v2, old, new):
        row = rows.get(x["id"])
        if (row is None or x["id"] != y["id"] or x["id"] != z["id"] or
                row["source"] != x["source"] or row["gold"] != x["gold_full"]):
            ap.error("predictions do not match the same development articles")
    budgets = {str(k): paired_coverage(rows, v2, old, new, k)
               for k in (4, 8, 16, 24)}
    summary = {"role": "seen_paired_v25_matched_locator_diagnostic",
               "n": len(v2), "budgets": budgets,
               "sha256": {str(path): sha256(path) for path in
                   (args.data, args.v2_predictions, args.old_v16_predictions,
                    args.new_v25_predictions)},
               "warning": "Cited silver candidate coverage is an upper bound, not editing accuracy or factual support."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    compact = {"role": summary["role"], "n": len(v2),
               "budgets": {k: {"old": v["old_reachable"],
                               "new": v["new_reachable"],
                               "gains": len(v["gains"]),
                               "losses": len(v["losses"])}
                           for k, v in budgets.items()},
               "old_reasons_at16": budgets["16"]["old_diagnosis"]["mutually_exclusive_reasons"],
               "new_reasons_at16": budgets["16"]["new_diagnosis"]["mutually_exclusive_reasons"]}
    print(json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
