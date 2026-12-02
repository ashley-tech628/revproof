"""Convert official FRUIT records to reference-labelled sentence edits.

V4 deliberately widens the training population beyond the short-span subset:
one changed sentence may contain a long or multiword replacement. It does not
claim to cover multi-sentence articles or insertion-only updates.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from fruit_local import extract as extract_local, reconstruct
from span_editor.common import sha256, write_json
from span_editor.v2_data import edit_references, split_evidence


_SHARD = re.compile(r"(train|dev)_(0000[0-9])\.jsonl")
_NUMBER = re.compile(r"\d+(?:[.,/–-]\d+)*")


def convert_row(raw):
    local, reason = extract_local(raw, max_chars=800)
    if local is None:
        return None, reason
    items = split_evidence(local["evidence"])
    if not items:
        return None, "ambiguous_evidence_items"
    refs = [i for i in edit_references(raw["target"], local["edit_index"],
                                     local["replacement"])
            if i < len(items) and items[i]]
    if not refs and raw["split"] == "train":
        return None, "missing_reference"
    new_numbers = set(_NUMBER.findall(local["replacement"])) - set(
        _NUMBER.findall(local["old"]))
    cited_evidence = " ".join(items[i] for i in refs)
    if raw["split"] == "train" and not new_numbers.issubset(set(_NUMBER.findall(cited_evidence))):
        return None, "new_number_absent_from_cited_evidence"
    row = {**local, "source_dataset": "FRUIT-WIKI-sentence-v4",
           "evidence_items": items, "reference_ids": refs,
           "new_numbers": sorted(new_numbers)}
    if reconstruct(row, row["replacement"]) != row["gold"]:
        return None, "roundtrip_mismatch"
    return row, None


def load(path, split):
    rows = []
    seen = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("source_dataset") != "FRUIT-WIKI-sentence-v4" or row.get("split") != split:
                raise ValueError("wrong v4 data or split")
            if row["id"] in seen:
                raise ValueError("duplicate v4 ID")
            if (split == "train" and not row["reference_ids"]) or any(
                    i >= len(row["evidence_items"]) or not row["evidence_items"][i]
                    for i in row["reference_ids"]):
                raise ValueError("invalid v4 references")
            if reconstruct(row, row["replacement"]) != row["gold"]:
                raise ValueError("v4 reconstruction mismatch")
            seen.add(row["id"])
            rows.append(row)
    if not rows:
        raise ValueError("empty v4 data")
    return rows


def convert_file(path, output, split, seen):
    match = _SHARD.fullmatch(Path(path).name)
    if not match or match.group(1) != split or (split == "dev") != (match.group(2) == "00009"):
        raise ValueError(f"invalid official split: {path}")
    counts = Counter()
    with Path(path).open(encoding="utf-8") as stream, output.open("a", encoding="utf-8") as dest:
        for line in stream:
            raw = json.loads(line)
            counts["read"] += 1
            if raw["id"] in seen:
                counts["duplicate_id"] += 1
                continue
            seen.add(raw["id"])
            row, reason = convert_row(raw)
            if row is None:
                counts[reason] += 1
            else:
                dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts["kept"] += 1
            if counts["read"] % 5000 == 0:
                print(f"V4 CONVERT {path}: {counts['read']} read, {counts['kept']} kept", flush=True)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.train)) != len(args.train):
        parser.error("duplicate training shard")
    args.output.mkdir(parents=True, exist_ok=True)
    train_out = args.output / "train.jsonl"
    dev_out = args.output / "dev.jsonl"
    for destination in (train_out, dev_out):
        destination.write_text("", encoding="utf-8")
    seen_train = set()
    train_counts = {str(path): convert_file(path, train_out, "train", seen_train)
                    for path in args.train}
    dev_counts = convert_file(args.dev, dev_out, "dev", set())
    train = load(train_out, "train")
    dev = load(dev_out, "dev")
    if {r["id"] for r in train} & {r["id"] for r in dev}:
        raise ValueError("train/development overlap")
    manifest = {"role": "single_sentence_reference_labelled_v4",
                "train_rows": len(train), "dev_rows": len(dev),
                "train_counts": train_counts, "dev_counts": dev_counts,
                "limits": "one changed sentence, <=800 characters; new numbers in cited evidence",
                "sha256": {str(path): sha256(path) for path in
                           [*args.train, args.dev, train_out, dev_out]}}
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
