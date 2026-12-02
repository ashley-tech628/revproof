"""Audit paired V20 Qwen14 predictions against earlier inspected silver rows."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.evaluate_focused_v17 import candidate_pool
from span_editor.locator_v16 import gold_reachable


ROOT = Path(__file__).resolve().parents[1]


def jsonl(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def exact(row, condition):
    return bool(row[condition]["scores"]["full_exact"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--examples", action="store_true")
    args = ap.parse_args()
    current = jsonl(args.predictions)
    v17 = jsonl(ROOT / "runs/focused_v17_datahub_5k_v2first_seen100/predictions.jsonl")
    v19 = jsonl(ROOT / "revproof_v19_boundary5k_seen100/predictions.jsonl")
    v2 = jsonl(ROOT / "runs/span_v2_next100/predictions.jsonl")[:100]
    v16 = jsonl(ROOT / "runs/locator_v16_colab_seen100_strict/predictions.jsonl")[:100]
    dev = {row["id"]: row for row in jsonl(ROOT / "data/fruit/span_v2/span_dev_v2.jsonl")}
    assert len(current) == len(v17) == len(v19) == len(v2) == len(v16) == 100
    assert [r["id"] for r in current] == [r["id"] for r in v17] == [r["id"] for r in v19]
    assert [r["id"] for r in current] == [r["id"] for r in v2] == [r["id"] for r in v16]
    assert all(r["id"] in dev for r in current)
    assert all(r["v2_forced"]["full"] == x["v2_forced"]["full"] for r, x in zip(current, v2))

    comparison = {}
    for name, prior in (("v2", v2), ("v17", v17), ("v19", v19)):
        key = "v2_forced" if name == "v2" else "predicted"
        comparison[name] = {
            "prior_exact": sum(exact(r, key) for r in prior),
            "v20_exact": sum(exact(r, "predicted") for r in current),
            "v20_gain_ids": [r["id"] for p, r in zip(prior, current)
                             if not exact(p, key) and exact(r, "predicted")],
            "v20_loss_ids": [r["id"] for p, r in zip(prior, current)
                             if exact(p, key) and not exact(r, "predicted")],
        }
    oracle_comparison = {}
    for name, prior in (("v17", v17), ("v19", v19)):
        oracle_comparison[name] = {
            "prior_exact": sum(exact(r, "oracle") for r in prior),
            "v20_exact": sum(exact(r, "oracle") for r in current),
            "v20_gain_ids": [r["id"] for p, r in zip(prior, current)
                             if not exact(p, "oracle") and exact(r, "oracle")],
            "v20_loss_ids": [r["id"] for p, r in zip(prior, current)
                             if exact(p, "oracle") and not exact(r, "oracle")],
        }

    strata = Counter()
    reach = Counter()
    example_ids = {}
    for prediction, prior, locator in zip(current, v2, v16):
        row = dev[prediction["id"]]
        gold_sentence = row["replacement"]
        old_sentence = row["source_sentences"][row["edit_index"]]
        oracle_ok = exact(prediction, "oracle")
        final_ok = exact(prediction, "predicted")
        pool = candidate_pool(prior, locator, 4, first="v2")
        def cited_reachable(candidate):
            return (candidate["sentence_index"] == row["edit_index"]
                    and candidate["evidence_id"] in row["reference_ids"]
                    and gold_reachable(old_sentence, gold_sentence,
                                       candidate["start"], candidate["end"]))
        first = pool[0] if pool else None
        any_reachable = any(cited_reachable(c) for c in pool)
        first_reachable = bool(first and cited_reachable(first))
        first_sentence = bool(first and first["sentence_index"] == row["edit_index"])
        first_citation = bool(first and first["evidence_id"] in row["reference_ids"])
        first_gold_bounds = bool(first_sentence and first["start"] == row["span_start"]
                                 and first["end"] == row["span_end"])
        bucket = ("both_exact" if oracle_ok and final_ok else
                  "oracle_only" if oracle_ok else
                  "final_only" if final_ok else "neither_exact")
        strata[bucket] += 1
        if bucket == "oracle_only":
            for label, value in (("first_sentence", first_sentence),
                                 ("first_citation", first_citation),
                                 ("first_gold_bounds", first_gold_bounds),
                                 ("first_cited_reachable", first_reachable),
                                 ("top4_cited_reachable", any_reachable)):
                if value:
                    reach[label] += 1
                    example_ids.setdefault(label, []).append(row["id"])
            if first_reachable:
                example_ids.setdefault("first_reachable_but_wrong_output", []).append(row["id"])
        if any_reachable:
            reach["all_top4_cited_reachable"] += 1
        if first_reachable:
            reach["all_top1_cited_reachable"] += 1

    result = {"comparison": comparison, "oracle_comparison": oracle_comparison,
              "strata": dict(strata), "reachability": dict(reach),
              "example_ids": example_ids,
              "warning": "Retrospective silver analysis on already inspected dev rows."}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.examples:
        focus = set(comparison["v17"]["v20_gain_ids"] +
                    comparison["v17"]["v20_loss_ids"] +
                    example_ids.get("top4_cited_reachable", []))
        old_by_id = {row["id"]: row for row in v17}
        for prediction in current:
            if prediction["id"] not in focus:
                continue
            row = dev[prediction["id"]]
            old = old_by_id[prediction["id"]]
            print(json.dumps({
                "id": prediction["id"],
                "gold_sentence": row["replacement"],
                "gold_span": row["new_span"],
                "v17_predicted": old["predicted"]["replacement"],
                "v20_predicted": prediction["predicted"]["replacement"],
                "v20_oracle": prediction["oracle"]["replacement"],
                "first_candidate": prediction["trials"][0] if prediction["trials"] else None,
            }, ensure_ascii=False))


if __name__ == "__main__":
    main()
