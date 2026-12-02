"""Measure oracle coverage of single evidence-value replacement on train rows.

This is a feasibility bound. It neither trains a model nor evaluates held-out
development IDs.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import ranked, sha256, write_json
from span_editor.v4_data import load
from span_editor.v4_plan import changed_span, table_fields


def word_char(char):
    return char.isalnum() or char in "_'’–-"


def aligned_change(old, new):
    """Return old/new edit spans expanded past a shared partial word suffix."""
    start, old_end, inserted = changed_span(old, new)
    new_end = start + len(inserted)
    while start and word_char(old[start - 1]) and word_char(new[start - 1]):
        start -= 1
    while (old_end < len(old) and new_end < len(new) and
           word_char(old[old_end]) and word_char(new[new_end])):
        old_end += 1
        new_end += 1
    assert old[:start] + new[start:new_end] + old[old_end:] == new
    return start, old_end, new[start:new_end]


def representable(row, max_value_chars=100):
    old, new = row["old"], row["replacement"]
    start, end, new_span = aligned_change(old, new)
    result = {"new_span": new_span, "old_span": old[start:end],
              "field": False, "passage": False, "field_location": None,
              "passage_location": None}
    if not new_span or len(new_span) > max_value_chars:
        return result
    for evidence_id in row["reference_ids"]:
        evidence = row["evidence_items"][evidence_id]
        for header, value in table_fields(evidence):
            if old[:start] + value + old[end:] == new:
                result["field"] = True
                result["field_location"] = {"evidence_id": evidence_id,
                                            "header": header, "value": value}
                break
        if new_span in evidence and old[:start] + new_span + old[end:] == new:
            result["passage"] = True
            result["passage_location"] = {"evidence_id": evidence_id}
    return result


def probe(rows, max_value_chars=100, examples=12):
    counts = Counter()
    misses = []
    for row in rows:
        result = representable(row, max_value_chars)
        group = "numeric" if row["new_numbers"] else "nonnumeric"
        counts["total"] += 1
        counts[group + "_total"] += 1
        for key in ("field", "passage"):
            counts[key] += result[key]
            counts[group + "_" + key] += result[key]
        counts["either"] += result["field"] or result["passage"]
        counts[group + "_either"] += result["field"] or result["passage"]
        if not (result["field"] or result["passage"]) and len(misses) < examples:
            misses.append({"id": row["id"], "numeric": bool(row["new_numbers"]),
                           "old_span": result["old_span"],
                           "new_span": result["new_span"],
                           "reference_ids": row["reference_ids"]})
    return {"counts": dict(counts), "miss_examples": misses,
            "warning": "Oracle representability on train labels is an upper bound, not model accuracy."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--max-train-rows", type=int, default=12000)
    parser.add_argument("--max-value-chars", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.max_train_rows, args.max_value_chars) < 1:
        parser.error("limits must be positive")
    rows = ranked(load(args.train, "train"))[:args.max_train_rows]
    report = {"role": "train_only_single_value_oracle_coverage_probe",
              "train_sha256": sha256(args.train),
              "max_train_rows": args.max_train_rows,
              "max_value_chars": args.max_value_chars,
              **probe(rows, args.max_value_chars)}
    write_json(args.output, report)
    print(json.dumps({"role": report["role"], "counts": report["counts"],
                      "warning": report["warning"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
