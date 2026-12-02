"""Recheck saved V11 outputs after restoring stripped source-boundary spaces.

This does not run the model or generate new candidates. The gold target is
read only to score the already saved predictions.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import tarfile

from span_editor.evaluate import summarize
from span_editor.evaluate_v2 import phrase_checks
from span_editor.evaluate_window_v11 import (choose, read_jsonl,
                                             relaxed_silver, score)
from span_editor.v2_data import load
from span_editor.window_v11 import restore_boundary_whitespace


ARCHIVE_MEMBER = "runs/span_window_v11_seen20/predictions.jsonl"


def read_saved(args):
    if args.archive:
        with tarfile.open(args.archive, "r:gz") as archive:
            return [json.loads(line) for line in archive.extractfile(ARCHIVE_MEMBER)]
    return list(read_jsonl(args.predictions))


def recheck(row, prior, max_chars, min_selector_prob, min_span_score):
    candidates = []
    affected = 0
    for original in prior["candidates"]:
        candidate = dict(original)
        index, evidence_id = candidate["sentence_index"], candidate["evidence_id"]
        old = row["source_sentences"][index]
        old_span = old[candidate["start"]:candidate["end"]]
        answer = restore_boundary_whitespace(old_span, candidate["answer"])
        affected += answer != candidate["phrase"]
        candidate["phrase"] = answer
        if "over_window_limit" in candidate["checks"]:
            candidate["evidence_flags"] = []
        else:
            surface = phrase_checks(answer, old_span, row["evidence_items"][evidence_id],
                                    old, max_chars)
            candidate["evidence_flags"] = [item for item in surface
                                            if item == "new_number_absent_from_context"]
            candidate["checks"] = [item for item in surface
                                   if item not in candidate["evidence_flags"]]
        candidate["full_exact"] = bool(answer and not candidate["checks"] and
                                       score(row, candidate, max_chars)["scores"]["full_exact"])
        candidates.append(candidate)
    forced = choose(candidates)
    gated = choose(candidates, min_selector_prob, min_span_score)
    result = {**prior, "candidates": candidates,
              "v11_forced": score(row, forced, max_chars),
              "v11_gated": score(row, gated, max_chars)}
    result["relaxed_silver"] = {name: relaxed_silver(row, result[name])
                                for name in ("v2_forced", "v11_forced")}
    return result, affected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-window-chars", type=int, default=240)
    parser.add_argument("--min-selector-prob", type=float, default=0.5)
    parser.add_argument("--min-span-score", type=float, default=0.0)
    args = parser.parse_args()
    if args.max_window_chars < 1 or not 0 <= args.min_selector_prob <= 1:
        parser.error("invalid recheck settings")
    gold = {row["id"]: row for row in load(args.data, "dev")}
    saved = read_saved(args)
    if not saved or len({item["id"] for item in saved}) != len(saved):
        parser.error("empty or duplicate saved predictions")
    results = []
    affected = 0
    for prior in saved:
        row = gold.get(prior["id"])
        if row is None or prior["source"] != row["source"] or prior["gold_full"] != row["gold"]:
            parser.error("prediction and development row mismatch")
        result, changed = recheck(row, prior, args.max_window_chars,
                                  args.min_selector_prob, args.min_span_score)
        results.append(result)
        affected += changed
    summary = {"role": "seen_v11_saved_output_boundary_space_recheck", "n": len(results),
               "affected_candidates": affected,
               "v11_exact_before": sum(r["v11_forced"]["scores"]["full_exact"] for r in saved),
               "conditions": {name: summarize(results, name) for name in
                              ("v2_forced", "v2_gated", "v11_forced", "v11_gated")},
               "candidate_exact_upper_bound": sum(any(c["full_exact"] for c in r["candidates"])
                                                  for r in results),
               "relaxed_silver_review_hints": {name: {
                   metric: sum(r["relaxed_silver"][name][metric] for r in results)
                   for metric in ("normalized_exact", "high_overlap_review_candidate")}
                   for name in ("v2_forced", "v11_forced")},
               "candidate_rejections": dict(Counter(reason for r in results
                                                    for c in r["candidates"]
                                                    for reason in c["checks"])),
               "warning": "Recomputed from saved outputs; semantic success still needs human review."}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    with (args.output / "manual_review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "id", "source", "silver_target", "evidence", "v2_revision",
            "v11_revision", "v2_exact", "v11_exact", "successful_revision_v2",
            "successful_revision_v11", "review_notes"))
        writer.writeheader()
        for result in results:
            writer.writerow({"id": result["id"], "source": result["source"],
                             "silver_target": result["gold_full"],
                             "evidence": gold[result["id"]]["evidence"],
                             "v2_revision": result["v2_forced"]["full"],
                             "v11_revision": result["v11_forced"]["full"],
                             "v2_exact": result["v2_forced"]["scores"]["full_exact"],
                             "v11_exact": result["v11_forced"]["scores"]["full_exact"],
                             "successful_revision_v2": "",
                             "successful_revision_v11": "", "review_notes": ""})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
