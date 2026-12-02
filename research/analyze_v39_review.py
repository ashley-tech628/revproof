"""Audit every V39 switch and missed exact candidate in the user archive."""

from collections import Counter
import json
from pathlib import Path
import sys
import tarfile

from span_editor.v2_data import load


def main(path):
    sys.stdout.reconfigure(encoding="utf-8")
    with tarfile.open(path, "r:gz") as tar:
        items = [json.loads(line) for line in tar.extractfile("predictions.jsonl") if line.strip()]
        summary = json.load(tar.extractfile("summary.json"))
        protocol = json.load(tar.extractfile("protocol.json"))
    rows = {r["id"]: r for r in load("data/fruit/span_v2/span_dev_v2.jsonl", "dev")}
    print("SUMMARY", summary)
    print("COUNTS", Counter((x["baseline_exact"], x["selected_exact"], x["union_exact"])
                            for x in items))
    print("PROTOCOL", protocol["frozen_rows_1_based"], protocol["ids"][:2],
          protocol["ids"][-2:])
    for position, x in enumerate(items, 261):
        if x["selected_full"] == x["baseline_full"] and not (x["union_exact"] and
                                                           not x["selected_exact"]):
            continue
        row = rows[x["id"]]
        print("\nROW", position, x["id"], "switched",
              x["selected_full"] != x["baseline_full"],
              "baseline/selected/union", x["baseline_exact"],
              x["selected_exact"], x["union_exact"], "F1",
              round(x["baseline_edit_f1"], 3), "->",
              round(x["selected_edit_f1"], 3), "decision", x["decision"])
        print("OLD", row["old"][:450])
        print("BASE", x["baseline_full"][:650])
        print("SELECTED", x["selected_full"][:650])
        print("SILVER", row["gold"][:650])
        for j, t in enumerate(x["new_trials"]):
            pred = t.get("prediction")
            if pred:
                print("TRIAL", j, "exact", pred["full"] == row["gold"],
                      "score", (t.get("answer") or {}).get("mean_token_logprob"),
                      "loc", t["location"], "phrase", pred["phrase"][:200])
                if pred["full"] == row["gold"] or j == x["decision"].get("selected_trial_index"):
                    print("TRIAL_EVIDENCE", row["evidence_items"][t["location"]["evidence_id"]][:650])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
