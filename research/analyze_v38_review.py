"""Read the user-supplied V38 review archive and inspect every switch."""

from collections import Counter
import json
from pathlib import Path
import sys
import tarfile

from span_editor.v2_data import load


def main(archive_path):
    sys.stdout.reconfigure(encoding="utf-8")
    with tarfile.open(archive_path, "r:gz") as tar:
        items = [json.loads(x) for x in tar.extractfile("predictions.jsonl") if x.strip()]
        summary = json.load(tar.extractfile("summary.json"))
        protocol = json.load(tar.extractfile("protocol.json"))
    rows = {row["id"]: row for row in load("data/fruit/span_v2/span_dev_v2.jsonl", "dev")}
    print("SUMMARY", summary)
    print("HASHES", protocol["source_sha256"], protocol["code_sha256"])
    print("SWITCHED", sum(x["selected_full"] != x["baseline_full"] for x in items))
    print("OUTCOMES", Counter((x["baseline_exact"], x["selected_exact"])
                              for x in items if x["selected_full"] != x["baseline_full"]))
    for position, item in enumerate(items, 231):
        if item["selected_full"] == item["baseline_full"]:
            continue
        row = rows[item["id"]]
        loc = item["selected_location"]
        print("\nROW", position, "ID", item["id"], "old", item["baseline_exact"],
              "selected", item["selected_exact"], "F1",
              round(item["baseline_edit_f1"], 3), "->",
              round(item["selected_edit_f1"], 3),
              "score", item["decision"]["baseline_score"], "->",
              item["decision"]["selected_score"],
              "location", loc,
              "silver_location", row["edit_index"],
              "cited", loc["evidence_id"] in row["reference_ids"])
        print("OLD", item["selected_old_sentence"][:450])
        print("BASE", item["baseline_replacement"][:450])
        print("SELECTED", item["selected_replacement"][:450])
        print("SILVER", item["silver_replacement"][:450])
        print("EVIDENCE", item["selected_evidence"][:650])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
