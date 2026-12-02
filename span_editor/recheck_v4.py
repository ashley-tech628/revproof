"""Offline recheck of saved v4 generations after a verifier change."""

import argparse
import hashlib
import json
from pathlib import Path

from .v4_plan import validate_edit


def candidate_checks(candidate):
    plan = candidate["plan"]
    if not plan:
        return candidate["checks"]
    new = plan["new_sentence"]
    start = plan["start"]
    old = new[:start] + plan["old_span"] + new[start + len(plan["new_span"]):]
    return validate_edit(old, new, plan["evidence"])


def recheck(path):
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    old_exact = old_changed = new_exact = new_changed = 0
    audit = []
    for row in rows:
        previous = row["v4_verified"]["plan"]
        candidate = next((c for c in row["candidates"]
                          if c["plan"] and not candidate_checks(c)), None)
        current = candidate["plan"] if candidate else None
        old_exact += int(row["v4_verified"]["scores"]["full_exact"])
        old_changed += int(row["v4_verified"]["scores"]["changed"])
        new_changed += current is not None
        new_exact += bool(current and current["sentence_index"] == row["gold_sentence_index"]
                          and current["new_sentence"] == row["gold_replacement"])
        prior_pair = ([previous["sentence_index"], previous["evidence_id"]]
                      if previous else None)
        current_pair = ([current["sentence_index"], current["evidence_id"]]
                        if current else None)
        if prior_pair != current_pair:
            audit.append({"id": row["id"], "previous_pair": prior_pair,
                          "current_pair": current_pair,
                          "current_silver_exact": bool(current and
                              current["sentence_index"] == row["gold_sentence_index"]
                              and current["new_sentence"] == row["gold_replacement"]),
                          "candidate_checks": [
                              {"pair": c["pair"], "before": c["checks"],
                               "after": candidate_checks(c)} for c in row["candidates"]
                              if c["plan"] and c["checks"] != candidate_checks(c)]})
    return {"role": "seen_prediction_offline_verifier_recheck", "n": len(rows),
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "archived": {"changed": old_changed, "silver_full_exact": old_exact},
            "rechecked": {"changed": new_changed, "silver_full_exact": new_exact},
            "selection_changes": audit,
            "warning": "Rechecks saved answers only. Seen silver labels are not a fresh model evaluation or factual-support audit."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = recheck(args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("n", "archived", "rechecked")},
                     indent=2))


if __name__ == "__main__":
    main()
