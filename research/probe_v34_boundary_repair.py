"""Offline, label-free boundary-repair proposals on saved V31 generations.

Gold is read only after the variants have been constructed, for diagnostics.
This probe does not claim an achievable selection score.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import tarfile

from span_editor.fusion_v27 import candidate


def member_rows(archive, suffix):
    matches = [item for item in archive if item.name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected one archive member ending in {suffix}")
    return [json.loads(line) for line in archive.extractfile(matches[0]) if line.strip()]


def saved_trials(qwen, v28, v31):
    selected = qwen.get("selected_candidate")
    if selected and qwen.get("predicted", {}).get("phrase"):
        yield "qwen", selected, qwen["predicted"]["phrase"]
    for trial in v28["new_trials"]:
        answer = trial.get("answer") or {}
        if answer.get("phrase"):
            yield "v28", trial["candidate"], answer["phrase"]
    for trial in v31["new_trials"]:
        answer = trial.get("answer") or {}
        if answer.get("phrase"):
            yield "v31", trial["candidate"], answer["phrase"]


def repair_variants(source, location, phrase, max_overlap=24):
    """Trim text repeated on either side of a predicted edit, without labels."""
    i, a, b = (location[name] for name in ("sentence_index", "start", "end"))
    old = source["source_sentences"][i]
    left, right = old[:a], old[b:]
    left_lengths = [n for n in range(1, min(len(left), len(phrase), max_overlap) + 1)
                    if left[-n:].casefold() == phrase[:n].casefold()]
    right_lengths = [n for n in range(1, min(len(right), len(phrase), max_overlap) + 1)
                     if right[:n].casefold() == phrase[-n:].casefold()]
    # Longest overlap first; both-sided repair handles phrases that echo context.
    options = [(0, 0)]
    options += [(n, 0) for n in left_lengths[-2:]]
    options += [(0, n) for n in right_lengths[-2:]]
    options += [(l, r) for l in left_lengths[-2:] for r in right_lengths[-2:]]
    seen = set()
    for l, r in options:
        if l + r >= len(phrase):
            continue
        cleaned = phrase[l:len(phrase) - r if r else len(phrase)]
        if cleaned in seen:
            continue
        seen.add(cleaned)
        result = candidate(source, location, cleaned, "boundary_repair")
        if result:
            yield {"full": result["full"], "phrase": cleaned,
                   "left_trim": l, "right_trim": r}


def probe(bundle, output):
    with tarfile.open(bundle, "r:gz") as archive:
        dev = {row["id"]: row for row in member_rows(archive, "span_dev_v2.jsonl")}
        qwen = member_rows(archive, "baseline_validation300/predictions.jsonl")[:100]
        v28 = member_rows(archive, "v28_multiloc_validation100/predictions.jsonl")
        v31 = member_rows(archive, "v31_new_locations100/predictions.jsonl")
    if len(qwen) != len(v28) or len(v28) != len(v31) or len(v31) != 100:
        raise ValueError("expected 100 paired frozen rows")
    totals = Counter()
    gains = []
    for q, a, b in zip(qwen, v28, v31):
        if len({q["id"], a["id"], b["id"]}) != 1:
            raise ValueError("unpaired IDs")
        row = dev[q["id"]]
        source = {"source": row["source"], "source_sentences": row["source_sentences"],
                  "evidence_items": row["evidence_items"]}
        base_exact = b["union_exact"]
        found = []
        for origin, loc, phrase in saved_trials(q, a, b):
            for variant in repair_variants(source, loc, phrase):
                if variant["left_trim"] == variant["right_trim"] == 0:
                    continue
                totals["repair_variants"] += 1
                if variant["full"] == row["gold"]:
                    found.append((origin, loc, phrase, variant))
        totals["base_exact"] += base_exact
        totals["repaired_union_exact"] += base_exact or bool(found)
        if found and not base_exact:
            origin, loc, phrase, variant = found[0]
            gains.append({"id": row["id"], "origin": origin,
                          "old_phrase": phrase, "repaired_phrase": variant["phrase"],
                          "left_trim": variant["left_trim"],
                          "right_trim": variant["right_trim"],
                          "source_sentence": row["source_sentences"][loc["sentence_index"]],
                          "evidence": row["evidence_items"][loc["evidence_id"]][:500]})
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps({**totals, "new_exact": len(gains),
        "warning": "Posthoc silver candidate union, not achieved selected accuracy."}, indent=2),
        encoding="utf-8")
    with (output / "new_exact.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "origin", "old_phrase",
            "repaired_phrase", "left_trim", "right_trim", "source_sentence", "evidence"])
        writer.writeheader()
        writer.writerows(gains)
    return totals, gains


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    counts, gains = probe(args.bundle, args.output)
    print(json.dumps({**counts, "new_exact": len(gains)}, indent=2))
