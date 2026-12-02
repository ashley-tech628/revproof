"""Retrospective silver splice coverage; never use this for inference ranking."""

import argparse
import json
from pathlib import Path

from span_editor.evaluate_focused_v17 import candidate_pool
from span_editor.locator_v16 import gold_reachable


def read_jsonl(path):
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--v2", type=Path, required=True)
    ap.add_argument("--v16", type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=100)
    args = ap.parse_args()
    rows = {r["id"]: r for r in read_jsonl(args.data)}
    v2, v16 = read_jsonl(args.v2)[:args.max_rows], read_jsonl(args.v16)[:args.max_rows]
    if len(v2) != len(v16) or any(x["id"] != y["id"] for x, y in zip(v2, v16)):
        raise ValueError("paired prediction IDs disagree")
    result = {}
    for limit in (1, 2, 4, 8, 16):
        cited_reconstructable = 0
        for x, y in zip(v2, v16):
            row = rows[x["id"]]
            old = row["source_sentences"][row["edit_index"]]
            if any(c["sentence_index"] == row["edit_index"] and
                   c["evidence_id"] in row["reference_ids"] and
                   gold_reachable(old, row["replacement"], c["start"], c["end"])
                   for c in candidate_pool(x, y, limit)):
                cited_reconstructable += 1
        result[str(limit)] = cited_reconstructable
    print(json.dumps({"n": len(v2), "cited_reconstructable_by_k": result,
                      "warning": "Retrospective silver upper bound, not generated accuracy."},
                     indent=2))


if __name__ == "__main__":
    main()
