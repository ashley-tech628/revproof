"""Audit V20 exhaustive candidate generation on the inspected 20-row pilot."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.locator_v16 import gold_reachable


ROOT = Path(__file__).resolve().parents[1]


def jsonl(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--review", action="store_true")
    args = ap.parse_args()
    preds = jsonl(args.predictions)
    dev = {r["id"]: r for r in jsonl(ROOT / "data/fruit/span_v2/span_dev_v2.jsonl")}
    v2 = jsonl(ROOT / "runs/span_v2_next100/predictions.jsonl")[:len(preds)]
    assert len(preds) == 20 and [r["id"] for r in preds] == [r["id"] for r in v2]
    assert len({r["id"] for r in preds}) == 20
    counts = Counter()
    rows = []
    for result in preds:
        gold = dev[result["id"]]
        old = gold["source_sentences"][gold["edit_index"]]
        def reconstructable(trial):
            return (trial["sentence_index"] == gold["edit_index"]
                    and trial["evidence_id"] in gold["reference_ids"]
                    and gold_reachable(old, gold["replacement"],
                                       trial["start"], trial["end"]))
        trials = result["trials"]
        possible = [i + 1 for i, t in enumerate(trials) if reconstructable(t)]
        exact = [i + 1 for i, t in enumerate(trials) if t["retrospective_full_exact"]]
        first = bool(result["predicted"]["scores"]["full_exact"])
        oracle = bool(result["oracle"]["scores"]["full_exact"])
        confidence = bool(result["confidence_selected"]["scores"]["full_exact"])
        category = ("selected_exact" if first else
                    "exact_in_pool_unselected" if exact else
                    "reachable_but_no_exact_generation" if possible else
                    "no_cited_reconstructable_candidate")
        counts[category] += 1
        counts["oracle_exact"] += oracle
        counts["first_exact"] += first
        counts["confidence_exact"] += confidence
        counts["reachable"] += bool(possible)
        counts["candidate_exact"] += bool(exact)
        counts["candidate_exact_v2"] += any(trials[i-1]["origin"] == "v2" for i in exact)
        counts["candidate_exact_v16"] += any(trials[i-1]["origin"] == "v16" for i in exact)
        counts["first_valid_not_reconstructable"] += bool(trials and not reconstructable(trials[0])
                                                        and trials[0]["status"] == "valid")
        rows.append({"id": result["id"], "category": category,
                     "oracle_exact": oracle, "first_exact": first,
                     "confidence_exact": confidence,
                     "reachable_ranks": possible, "exact_ranks": exact,
                     "exact_origins": [trials[i-1]["origin"] for i in exact],
                     "gold_phrase": gold["new_span"],
                     "first_phrase": trials[0]["answer"]["phrase"] if trials and trials[0]["answer"] else None,
                     "first_old": old[trials[0]["start"]:trials[0]["end"]]
                                  if trials and trials[0]["sentence_index"] == gold["edit_index"] else None})
    print(json.dumps({"counts": dict(counts), "rows": rows}, indent=2))
    if args.review:
        for result, summary in zip(preds, rows):
            gold = dev[result["id"]]
            selected = result["trials"][0]
            evidence_id = selected["evidence_id"]
            print(json.dumps({
                "id": result["id"],
                "category": summary["category"],
                "old": gold["source_sentences"][gold["edit_index"]],
                "gold": gold["replacement"],
                "predicted": result["predicted"]["replacement"],
                "selected_evidence_id": evidence_id,
                "selected_evidence": gold["evidence_items"][evidence_id][:550],
                "selected_evidence_is_silver_ref": evidence_id in gold["reference_ids"],
                "exact_ranks": summary["exact_ranks"],
            }, ensure_ascii=True))


if __name__ == "__main__":
    main()
