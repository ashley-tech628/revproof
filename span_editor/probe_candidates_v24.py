"""Decompose missed silver edits into sentence, citation, and span coverage."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate_focused_v17 import candidate_pool
from span_editor.focused_v19 import replacement_for_window
from span_editor.locator_v16 import NUMBER, gold_span
from span_editor.propose_train_v22 import select_ranker_edits
from span_editor.rank_candidates_v22 import silver_reachable, source_hash
from span_editor.train_ranker_v22 import held_article
from span_editor.v2_data import load as load_v2


def inspect(edit, candidates):
    """Inspect candidate coverage using the target strictly for diagnostics."""
    index = edit.get("edit_index", edit.get("sentence_index"))
    old = edit["source_sentences"][index]
    cited = set(edit["reference_ids"])
    sentence = [c for c in candidates if c["sentence_index"] == index]
    cited_pairs = [c for c in sentence if c["evidence_id"] in cited]
    span_hits = [c for c in sentence if replacement_for_window(
        old, edit["replacement"], c["start"], c["end"], 80) is not None]
    reachable = [silver_reachable(edit, c) for c in candidates]
    gold = gold_span(edit)
    bounded_gold = bool(gold and replacement_for_window(
        old, edit["replacement"], gold[0], gold[1], 80) is not None)
    if any(reachable):
        reason = "reachable"
    elif not sentence:
        reason = "missing_target_sentence"
    elif not cited_pairs:
        reason = "missing_cited_pair"
    elif not span_hits:
        reason = "missing_reconstructable_span"
    else:
        reason = "cited_pair_span_on_different_candidates"
    return {"id": edit["id"], "reason": reason,
            "candidate_count": len(candidates),
            "bounded_gold_span": bounded_gold,
            "target_sentence_in_pool": bool(sentence),
            "cited_pair_in_pool": bool(cited_pairs),
            "reconstructable_span_in_pool": bool(span_hits),
            "joint_reachable": any(reachable),
            "first_reachable": bool(reachable and reachable[0]),
            "top4_reachable": any(reachable[:4]),
            "numeric": bool(set(NUMBER.findall(edit["replacement"])) -
                            set(NUMBER.findall(old)))}


def summarize(rows):
    counts = Counter()
    for row in rows:
        counts["n"] += 1
        counts["reasons." + row["reason"]] += 1
        for key in ("bounded_gold_span", "target_sentence_in_pool",
                    "cited_pair_in_pool", "reconstructable_span_in_pool",
                    "joint_reachable", "first_reachable", "top4_reachable",
                    "numeric"):
            counts[key] += row[key]
    return {"n": len(rows),
            "components": {key: counts[key] for key in (
                "bounded_gold_span", "target_sentence_in_pool",
                "cited_pair_in_pool", "reconstructable_span_in_pool",
                "joint_reachable", "first_reachable", "top4_reachable",
                "numeric")},
            "mutually_exclusive_reasons": {key.removeprefix("reasons."): value
                for key, value in sorted(counts.items()) if key.startswith("reasons.")}}


def jsonl(path):
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("v2_train", "v2_dev", "v10_train", "v10_dev",
                 "train_proposals", "v2_predictions", "v16_predictions", "output"):
        ap.add_argument("--" + name.replace("_", "-"), required=True, type=Path)
    ap.add_argument("--max-dev-rows", type=int, default=100)
    ap.add_argument("--max-candidates", type=int, default=8)
    args = ap.parse_args()
    if args.max_dev_rows < 1 or args.max_candidates < 1:
        ap.error("row and candidate limits must be positive")
    manifest_path = args.train_proposals.with_suffix(".manifest.json")
    if not manifest_path.is_file():
        ap.error("V22 proposal manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("role") != "train_inference_candidate_pool_v22" or
            manifest.get("max_ranker_edits") != 5000 or
            manifest.get("data_sha256") != {str(p): sha256(p) for p in
                (args.v2_train, args.v2_dev, args.v10_train, args.v10_dev)}):
        ap.error("V22 proposal manifest does not match these inputs")
    edits = select_ranker_edits(args.v2_train, args.v10_train, 5000,
                                manifest["v16_v2_rows"], manifest["v16_v10_edits"])
    proposals = jsonl(args.train_proposals)
    if len(edits) != len(proposals):
        ap.error("V22 proposal collection is incomplete")
    held = []
    for edit, saved in zip(edits, proposals):
        if edit["id"] != saved["id"] or source_hash(edit) != saved["source_sha256"]:
            ap.error("V22 proposal rows do not align with training edits")
        if held_article(edit["id"]):
            held.append(inspect(edit, saved["candidates"]))
    dev = {r["id"]: r for r in load_v2(args.v2_dev, "dev")}
    v2 = jsonl(args.v2_predictions)[:args.max_dev_rows]
    v16 = jsonl(args.v16_predictions)[:args.max_dev_rows]
    if not v2 or len(v2) != len(v16) or len({r["id"] for r in v2}) != len(v2):
        ap.error("paired development predictions are incomplete or duplicated")
    dev_rows = []
    for x, y in zip(v2, v16):
        row = dev.get(x["id"])
        if row is None or y["id"] != x["id"] or row["source"] != x["source"]:
            ap.error("paired development predictions do not align")
        pool = candidate_pool(x, y, args.max_candidates, first="v2")
        dev_rows.append(inspect(row, pool))
    result = {"role": "seen_silver_candidate_coverage_v24",
              "train_held": summarize(held), "dev_inspected": summarize(dev_rows),
              "dev_ids": [x["id"] for x in dev_rows],
              "source_sha256": {str(p): sha256(p) for p in
                  (args.train_proposals, args.v2_dev,
                   args.v2_predictions, args.v16_predictions)},
              "warning": "Silver location/citation coverage is an upper bound, not factual support or editing accuracy."}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2),
                                              encoding="utf-8")
    with (args.output / "rows.jsonl").open("w", encoding="utf-8") as stream:
        for split, rows in (("train_held", held), ("dev_inspected", dev_rows)):
            for row in rows:
                stream.write(json.dumps({"split": split, **row}) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
