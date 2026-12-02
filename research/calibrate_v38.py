"""Exploratory inspection of saved V28 real candidates on frozen rows 1-100."""

import json
from pathlib import Path
import sys
import tarfile

from span_editor.select_multiloc_v38 import choose


def rows(tar, member):
    return [json.loads(line) for line in tar.extractfile(member) if line.strip()]


def main(path):
    with tarfile.open(path, "r:gz") as tar:
        qwen = rows(tar, "runs/qwen14_v21_baseline_validation300/predictions.jsonl")[:100]
        v28 = rows(tar, "runs/v28_multiloc_validation100/predictions.jsonl")
    sys.stdout.reconfigure(encoding="utf-8")
    baseline_exact = selected_exact = gains = losses = switches = 0
    for i, (old, extra) in enumerate(zip(qwen, v28), 1):
        selected_full, decision = choose(old, extra["new_trials"])
        base_ok = old["predicted"]["full"] == old["gold"]
        selected_ok = selected_full == old["gold"]
        baseline_exact += base_ok
        selected_exact += selected_ok
        gains += selected_ok and not base_ok
        losses += base_ok and not selected_ok
        switches += selected_full != old["predicted"]["full"]
        proposals = []
        if old["selected_candidate"]:
            valid = [x for x in old["trials"] if x["status"] == "valid"]
            if valid:
                proposals.append(("baseline", valid[0]["answer"]["mean_token_logprob"],
                                  old["predicted"]["full"], old["selected_candidate"]))
        for trial in extra["new_trials"]:
            if trial["status"] == "valid" and trial["prediction"]:
                proposals.append(("v28", trial["answer"]["mean_token_logprob"],
                                  trial["prediction"]["full"], trial["candidate"]))
        if not proposals:
            continue
        best = max(proposals, key=lambda x: x[1])
        baseline_correct = old["predicted"]["full"] == old["gold"]
        selected_correct = best[2] == old["gold"]
        if baseline_correct != selected_correct:
            baseline_score = proposals[0][1] if proposals[0][0] == "baseline" else None
            print("GAIN" if selected_correct else "LOSS", i, old["id"],
                  "baseline_score", baseline_score, "selected_score", best[1],
                  "baseline_location", old["selected_candidate"],
                  "selected_location", best[3])
            print("BASE", old["predicted"]["full"][:350])
            print("CHOSEN", best[2][:350])
            print("SILVER", old["gold"][:350])
    print("FROZEN-1-100 EXPLORATORY RULE", {"baseline_exact": baseline_exact,
          "selected_exact": selected_exact, "gains": gains, "losses": losses,
          "switches": switches})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
