"""Convert the publisher's 914-example FRUIT gold TFRecord to evaluation JSONL.

Inference reads only inputonly.jsonl.  inputlabels.jsonl is written separately
and must be passed only to the score command after inference is complete.
"""

import argparse
import json
from pathlib import Path

from fruit_data import normalize_fruit
from span_editor.common import sha256
from span_editor.full_edit_v42 import (read_tfrecord, require_gold_file,
                                      source_sentences, evidence_items)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold-tfrecord", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    require_gold_file(args.gold_tfrecord)
    if not args.gold_tfrecord.is_file():
        ap.error("gold TFRecord missing")
    args.output.mkdir(parents=True, exist_ok=True)
    inputs_path = args.output / "inputonly.jsonl"
    labels_path = args.output / "inputlabels.jsonl"
    input_tmp = args.output / "inputonly.jsonl.partial"
    label_tmp = args.output / "inputlabels.jsonl.partial"
    if inputs_path.exists() or labels_path.exists():
        ap.error("gold conversion output exists; choose a fresh directory")
    count = 0
    with input_tmp.open("w", encoding="utf-8") as input_file, \
         label_tmp.open("w", encoding="utf-8") as label_file:
        for row in read_tfrecord(args.gold_tfrecord):
            source_sentences(row["inputs"])
            if not evidence_items(row["inputs"]):
                raise ValueError(f"gold row {count} lacks numbered evidence")
            source, gold = normalize_fruit(row["inputs"], row["targets"])
            item = {"row_index": count, "inputs": row["inputs"],
                    "normalized_inputs": source}
            input_file.write(json.dumps(item, ensure_ascii=False) + "\n")
            label_file.write(json.dumps({**item, "targets": row["targets"],
                                         "normalized_targets": gold},
                                        ensure_ascii=False) + "\n")
            count += 1
    if count != 914:
        raise ValueError(f"expected 914 official gold rows, found {count}")
    input_tmp.replace(inputs_path)
    label_tmp.replace(labels_path)
    manifest = {"role": "official_FRUIT_WIKI_gold_test_all_evidence",
                "n": count, "tfrecord_sha256": sha256(args.gold_tfrecord),
                "inputonly_sha256": sha256(inputs_path),
                "inputlabels_sha256": sha256(labels_path),
                "warning": "Do not use these gold labels for selection, training, or thresholds."}
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
