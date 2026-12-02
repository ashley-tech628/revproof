"""CPU-only coverage check for expanded V2 edit windows on seen silver rows."""

import argparse
import json
from pathlib import Path

from span_editor.evaluate_window_v11 import read_jsonl, window_coverage
from span_editor.full_edits_v10 import sha256
from span_editor.v2_data import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--v2-predictions", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=100)
    parser.add_argument("--max-candidates", type=int, default=8)
    args = parser.parse_args()
    if min(args.max_rows, args.max_candidates) < 1:
        parser.error("row and candidate limits must be positive")
    rows = {row["id"]: row for row in load(args.data, "dev")}
    predictions = list(read_jsonl(args.v2_predictions))[:args.max_rows]
    if not predictions or len({p["id"] for p in predictions}) != len(predictions):
        parser.error("empty or duplicate V2 predictions")
    for prediction in predictions:
        row = rows.get(prediction["id"])
        if (row is None or prediction["source"] != row["source"] or
                prediction["gold_full"] != row["gold"]):
            parser.error("V2 prediction and development row mismatch")
    result = {"role": "seen_silver_window_coverage_upper_bound",
              "n": len(predictions),
              "max_candidates": args.max_candidates,
              "dev_sha256": sha256(args.data),
              "v2_predictions_sha256": sha256(args.v2_predictions),
              "coverage": {str(radius): sum(window_coverage(
                  rows[p["id"]], p["candidates"][:args.max_candidates], radius)
                  for p in predictions) for radius in (0, 20, 40, 80)},
              "warning": "Silver-only location and cited-reference upper bound; no replacement is generated."}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
