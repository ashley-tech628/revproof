"""Pair v2 and v4 on identical frozen IDs and export a blinded evidence audit."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from span_editor.common import sha256, write_json


def read(path):
    rows = [json.loads(line) for line in Path(path).open(encoding="utf-8")]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate prediction IDs")
    return {r["id"]: r for r in rows}


def compare(v2, v4):
    if set(v2) != set(v4):
        raise ValueError("v2 and v4 IDs differ")
    pairs = []
    for identifier in v4:
        a, b = v2[identifier], v4[identifier]
        if a["source"] != b["source"] or a["gold_full"] != b["gold_full"]:
            raise ValueError(f"source or target mismatch for ID {identifier}")
        pairs.append((a, b))
    result = {"n": len(pairs)}
    for label, key in (("v2_forced", "v2_forced"),
                       ("v4_unverified", "v4_unverified"),
                       ("v4_verified", "v4_verified")):
        result[label] = {
            "full_exact": sum((a if label == "v2_forced" else b)[key]
                              ["scores"]["full_exact"] for a, b in pairs),
            "changed": sum((a if label == "v2_forced" else b)[key]
                           ["scores"]["changed"] for a, b in pairs)}
    result["v4_verified_only_exact"] = sum(
        not a["v2_forced"]["scores"]["full_exact"] and
        b["v4_verified"]["scores"]["full_exact"] for a, b in pairs)
    result["v2_only_exact"] = sum(
        a["v2_forced"]["scores"]["full_exact"] and
        not b["v4_verified"]["scores"]["full_exact"] for a, b in pairs)
    for group, subset in (("numeric", [p for p in pairs if p[1]["gold_new_numbers"]]),
                          ("nonnumeric", [p for p in pairs if not p[1]["gold_new_numbers"]])):
        result[group] = {"n": len(subset),
                         "v2_exact": sum(a["v2_forced"]["scores"]["full_exact"]
                                         for a, _ in subset),
                         "v4_verified_exact": sum(b["v4_verified"]["scores"]["full_exact"]
                                                  for _, b in subset)}
    return pairs, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--v4", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-count", type=int, default=40)
    args = parser.parse_args()
    if args.audit_count < 1:
        parser.error("audit count must be positive")
    pairs, report = compare(read(args.v2), read(args.v4))
    report.update({"role": "paired_frozen_silver_v2_v4",
                   "v2_sha256": sha256(args.v2), "v4_sha256": sha256(args.v4),
                   "warning": "Silver exact and automatic evidence checks are not human factual judgments."})
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "paired_summary.json", report)
    sample = sorted(pairs, key=lambda p: hashlib.sha256(
        str(p[0]["id"]).encode()).digest())[:args.audit_count]
    key = {}
    with (args.output / "audit_blind.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "id", "source", "evidence", "output_A", "output_B",
            "A_supported", "B_supported", "A_old_fact_removed",
            "B_old_fact_removed", "A_other_facts_preserved",
            "B_other_facts_preserved", "A_useful_partial", "B_useful_partial",
            "silver_target_quality", "notes"])
        writer.writeheader()
        for a, b in sample:
            identifier = a["id"]
            swap = hashlib.sha256(f"v4-blind:{identifier}".encode()).digest()[0] & 1
            old = a["v2_forced"]["full"]
            new = b["v4_verified"]["full"]
            writer.writerow({"id": identifier, "source": a["source"],
                             "evidence": a["evidence"],
                             "output_A": new if swap else old,
                             "output_B": old if swap else new})
            key[str(identifier)] = {"A": "v4_verified" if swap else "v2_forced",
                                    "B": "v2_forced" if swap else "v4_verified",
                                    "gold_full": a["gold_full"]}
    write_json(args.output / "audit_key_keep_separate.json", key)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
