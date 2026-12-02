"""Offline audit of the uploaded V9 pilot against the archived V2 candidates.

This is a diagnostic on previously inspected development examples, not a test
set score. It needs no model, GPU, or gold fields during candidate selection.
"""

import json
import argparse
from pathlib import Path
import re
import sys
import tarfile
from collections import Counter


V2_MEMBER = "runs/span_v2_next100/predictions.jsonl"
BARE_SLOT = re.compile(r"(?<![\w{])V(\d+)(?![\w}])")


def records(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v9-predictions", type=Path, required=True)
    ap.add_argument("--v2-archive", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    from span_editor.v2_data import split_evidence
    from span_editor.v9_plan import evidence_slots, gold_template, realize

    v9 = records(args.v9_predictions.read_text(encoding="utf-8"))
    with tarfile.open(args.v2_archive, "r:gz") as archive:
        v2 = records(archive.extractfile(V2_MEMBER).read().decode("utf-8"))
    by_id = {row["id"]: row for row in v2}
    counts = Counter()
    rows = []
    for row in v9:
        prior = by_id[row["id"]]
        assert row["source"] == prior["source"]
        assert len(row["candidates"]) <= len(prior["candidates"])
        items = split_evidence(prior["evidence"])
        gold_loc = (prior["gold_sentence_index"], prior["gold_span_start"],
                    prior["gold_span_end"])
        gold_in_candidates = any(
            (c["sentence_index"], c["start"], c["end"]) == gold_loc
            for c in prior["candidates"][:len(row["candidates"])]
        )
        counts["gold_location_in_candidates"] += gold_in_candidates
        counts["gold_reference_and_location_in_candidates"] += any(
            (c["sentence_index"], c["start"], c["end"]) == gold_loc
            and c["evidence_id"] in prior["gold_reference_ids"]
            for c in prior["candidates"][:len(row["candidates"])]
        )
        copyable_at_gold_location = False
        for candidate in prior["candidates"][:len(row["candidates"])]:
            if (candidate["sentence_index"], candidate["start"],
                    candidate["end"]) != gold_loc:
                continue
            item = items[candidate["evidence_id"]]
            template, slot = gold_template(row["gold_new_span"],
                                           candidate["old_span"],
                                           evidence_slots(item))
            if slot is not None:
                copyable_at_gold_location = True
        counts["copyable_gold_at_gold_location"] += copyable_at_gold_location
        counts["gold_phrase_among_raw_valid"] += any(
            c["reason"] is None and c["phrase"] == row["gold_new_span"]
            for c in row["candidates"])
        counts["v2_forced_exact"] += row["v2_forced"]["scores"]["full_exact"]
        counts["v9_raw_exact"] += row["v9_raw"]["scores"]["full_exact"]
        repaired = []
        for actual, candidate in zip(row["candidates"], prior["candidates"]):
            assert all(actual[key] == candidate[key] for key in
                       ("sentence_index", "evidence_id", "start", "end"))
            if actual["reason"] != "invalid_copy_marker":
                continue
            marker_hits = list(BARE_SLOT.finditer(actual["answer"]))
            if len(marker_hits) != 1 or "{" in actual["answer"]:
                continue
            fixed = BARE_SLOT.sub(lambda m: "{V" + m.group(1) + "}",
                                  actual["answer"])
            item = items[candidate["evidence_id"]]
            slots = evidence_slots(item)
            phrase, slot, reason = realize(fixed, slots, candidate["old_span"], item)
            counts["single_bare_marker"] += 1
            counts["repaired_valid"] += reason is None
            if reason is None:
                repaired.append({"candidate": candidate, "phrase": phrase,
                                 "slot": slot})
                counts["repaired_phrase_gold"] += phrase == row["gold_new_span"]
                counts["repaired_phrase_gold_at_gold_location"] += (
                    phrase == row["gold_new_span"] and
                    (candidate["sentence_index"], candidate["start"],
                     candidate["end"]) == gold_loc)
        rows.append({"id": row["id"], "gold": row["gold_new_span"],
                     "gold_location_available": gold_in_candidates,
                     "repaired": [{"phrase": x["phrase"],
                                   "value": x["slot"]["value"] if x["slot"] else None}
                                  for x in repaired[:2]]})
    report = {"role": "seen_v9_offline_failure_audit", "n": len(v9),
              "counts": dict(counts),
              "sample_repaired": [r for r in rows if r["repaired"]][:8],
              "warning": "Previously inspected silver development rows."}
    result = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
