"""Exploratory CPU replay of the V39 gate on previously inspected outputs."""

from collections import Counter
import json
from pathlib import Path
import sys
import tarfile

from span_editor.evaluate import edit_content_f1
from span_editor.safe_select_v39 import safe_choose
from span_editor.v2_data import load


def member_rows(tar, name):
    return [json.loads(line) for line in tar.extractfile(name) if line.strip()]


def replay(rows, qwen, trials, start):
    counts = Counter()
    reasons = Counter()
    f1_old = f1_new = 0.0
    for i, (row, baseline, candidate_trials) in enumerate(zip(rows, qwen, trials), start):
        selected, decision = safe_choose(row, baseline, candidate_trials)
        base_full = baseline["predicted"]["full"]
        gold = row["gold"]
        counts["n"] += 1
        counts["baseline_exact"] += base_full == gold
        counts["selected_exact"] += selected == gold
        counts["gain"] += selected == gold and base_full != gold
        counts["loss"] += base_full == gold and selected != gold
        counts["switch"] += selected != base_full
        f1_old += edit_content_f1(row["source"], base_full, gold)
        f1_new += edit_content_f1(row["source"], selected, gold)
        reasons[decision["v39_reason"]] += 1
        if selected != base_full:
            print("SWITCH", i, row["id"], "baseline", base_full == gold,
                  "selected", selected == gold, decision["v39_reason"])
    print("COUNTS", dict(counts), "EDIT_F1", f1_old / counts["n"],
          f1_new / counts["n"], "REASONS", dict(reasons))


def main(bundle, v38, baseline_path):
    sys.stdout.reconfigure(encoding="utf-8")
    dev = {row["id"]: row for row in load("data/fruit/span_v2/span_dev_v2.jsonl", "dev")}
    with tarfile.open(bundle, "r:gz") as tar:
        qwen100 = member_rows(tar, "runs/qwen14_v21_baseline_validation300/predictions.jsonl")[:100]
        v28 = member_rows(tar, "runs/v28_multiloc_validation100/predictions.jsonl")
    print("INSPECTED FIRST 100")
    replay([dev[x["id"]] for x in qwen100], qwen100,
           [x["new_trials"] for x in v28], 1)
    with tarfile.open(v38, "r:gz") as tar:
        v38_rows = member_rows(tar, "predictions.jsonl")
    qwen300 = [json.loads(line) for line in baseline_path.open(encoding="utf-8")]
    qwen30 = qwen300[230:260]
    print("INSPECTED V38 30")
    replay([dev[x["id"]] for x in qwen30], qwen30,
           [x["new_trials"] for x in v38_rows], 231)


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:4]))
