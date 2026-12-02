"""Recompute paired and transfer-subgroup diagnostics from a V36c review tarball."""

import argparse
import csv
import io
import json
from pathlib import Path
import tarfile


# Fixed after inspecting only the old/silver sentence types, before reading scores.
TRANSFER_IDS = {1404167, 38690379, 8561226, 59627108, 61431544,
                55442181, 56219186, 46371868}


def condition(rows, name):
    old = [row[name]["baseline_prediction"] for row in rows]
    new = [row[name]["chosen_prediction"] for row in rows]
    old_exact = [bool(x["scores"]["full_exact"]) for x in old]
    new_exact = [bool(x["scores"]["full_exact"]) for x in new]
    return {
        "n": len(rows),
        "baseline_exact": sum(old_exact),
        "v36c_exact": sum(new_exact),
        "paired_gains": sum(not a and b for a, b in zip(old_exact, new_exact)),
        "paired_losses": sum(a and not b for a, b in zip(old_exact, new_exact)),
        "baseline_edit_f1": sum(x["scores"]["edit_content_f1"] for x in old) / len(rows),
        "v36c_edit_f1": sum(x["scores"]["edit_content_f1"] for x in new) / len(rows),
        "changed_outputs": sum(a["full"] != b["full"] for a, b in zip(old, new)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    with tarfile.open(args.archive, "r:gz") as archive:
        rows = [json.loads(line) for line in archive.extractfile("predictions.jsonl")
                .read().decode("utf-8").splitlines() if line.strip()]
        review = list(csv.DictReader(io.StringIO(
            archive.extractfile("manual_review.csv").read().decode("utf-8-sig"))))
        reported = json.loads(archive.extractfile("summary.json").read())
    if len(rows) != 30 or len(review) != 30:
        raise ValueError("expected 30 paired rows")
    if [str(x["id"]) for x in rows] != [x["id"] for x in review]:
        raise ValueError("row IDs differ between predictions and review")
    if reported["n"] != 30:
        raise ValueError("summary count differs")
    transfer = [row for row in rows if row["id"] in TRANSFER_IDS]
    if len(transfer) != 8:
        raise ValueError("fixed transfer subgroup differs")
    result = {
        "role": "v36c_frozen_hard30_reanalysis",
        "all": {name: condition(rows, name) for name in ("oracle", "predicted")},
        "transfer8": {name: condition(transfer, name) for name in ("oracle", "predicted")},
        "transfer_ids": sorted(TRANSFER_IDS),
        "warning": "Silver exact and edit F1 are not factual support or semantic success.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
