"""Pair V34 with archived V26 and write a retrospective, single-reviewer audit.

The semantic labels below are provisional human judgments, not model outputs
or confirmed research scores. Gold and cited references are used only here.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import tarfile


# Row: baseline complete, baseline primary, recheck complete, recheck primary,
# brief rationale. "unclear" is excluded from the conservative success count.
LABELS = {
    101: ("no", "yes", "no", "yes", "Odisha FC correct; league omitted"),
    102: ("no", "no", "no", "no", "1988 origin omitted"),
    103: ("no", "no", "no", "no", "Dundee United paired with contradictory MLS league"),
    104: ("no", "no", "no", "no", "wrong evidence and duplicated crime comedy"),
    105: ("no", "no", "no", "no", "edited wrong sentence"),
    106: ("yes", "yes", "yes", "yes", "Debbie and Deb Butterworth are same evidenced person"),
    107: ("no", "no", "no", "no", "CBS Interactive remains"),
    108: ("no", "no", "no", "no", "wrong rider and old year retained"),
    109: ("no", "no", "no", "no", "edited wrong sentence"),
    110: ("no", "no", "no", "no", "edited wrong sentence"),
    111: ("yes", "yes", "yes", "yes", "silver exact"),
    112: ("no", "no", "no", "no", "edited wrong sentence"),
    113: ("yes", "yes", "yes", "yes", "same governor and new patron facts, reordered"),
    114: ("no", "unclear", "no", "unclear", "Al-Batin correct; retained loan relation unverified"),
    115: ("yes", "yes", "yes", "yes", "Barrow correct; retained defender role harmless"),
    116: ("no", "yes", "no", "yes", "Ayeyawady correct; league name omitted"),
    117: ("yes", "yes", "yes", "yes", "silver exact"),
    118: ("unclear", "unclear", "unclear", "unclear",
          "silver paraphrases old Meath fact; recheck names county team more clearly"),
    119: ("no", "no", "no", "no", "2020 F2 and ART not supplied"),
    120: ("yes", "yes", "yes", "yes", "Shabab Al-Ahli spelling variant; UAE league retained"),
    121: ("no", "no", "no", "no", "wrong college added"),
    122: ("yes", "yes", "yes", "yes", "silver exact"),
    123: ("no", "no", "no", "no", "wrong evidence; Katusha unsupported by selected item"),
    124: ("no", "no", "no", "no", "edited wrong sentence"),
    125: ("no", "unclear", "no", "unclear",
          "Rapid correct, but stale loan relation unverified; recheck input too long"),
    126: ("no", "no", "no", "no", "edited wrong sentence"),
    127: ("no", "no", "no", "no", "Late Jurassic detail omitted"),
    128: ("no", "no", "no", "no", "edited wrong sentence"),
    129: ("no", "no", "no", "no", "edited wrong sentence"),
    130: ("no", "no", "no", "no", "The Package omitted"),
}


def member_bytes(archive, suffix):
    matches = [item for item in archive if item.name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected one archive member ending in {suffix}")
    return archive.extractfile(matches[0]).read()


def jsonl(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def analyze(v34_bundle, v31_bundle, csv_path, summary_path):
    with tarfile.open(v34_bundle, "r:gz") as archive:
        saved = jsonl(member_bytes(archive, "predictions.jsonl"))
        protocol = json.loads(member_bytes(archive, "protocol.json"))
        reported = json.loads(member_bytes(archive, "summary.json"))
    with tarfile.open(v31_bundle, "r:gz") as archive:
        baseline_bytes = member_bytes(archive, "baseline_validation300/predictions.jsonl")
        baseline = jsonl(baseline_bytes)
        dev = {r["id"]: r for r in jsonl(member_bytes(archive, "span_dev_v2.jsonl"))}
    if hashlib.sha256(baseline_bytes).hexdigest() != protocol["baseline_sha256"]:
        raise ValueError("baseline archive hash differs from V34 protocol")
    start, count = protocol["start"], protocol["count"]
    if (start != 100 or count != 30 or len(saved) != 30 or len(baseline) != 300 or
            [r["id"] for r in saved] != protocol["ids"] or
            [r["id"] for r in baseline[start:start + count]] != protocol["ids"] or
            set(LABELS) != set(range(101, 131))):
        raise ValueError("unexpected cohort or review labels")
    records = []
    for n, (result, prior) in enumerate(zip(saved, baseline[start:start + count]), 101):
        row = dev[result["id"]]
        location = result["location"]
        if (result["baseline_full"] != prior["predicted"]["full"] or
                result["baseline_exact"] != (prior["predicted"]["full"] == row["gold"])):
            raise ValueError(f"unpaired saved row {n}")
        complete, primary, new_complete, new_primary, rationale = LABELS[n]
        fallback = result["status"] != "valid"
        records.append({
            "frozen_row": n, "id": row["id"],
            "gold_sentence_index": row["edit_index"],
            "selected_sentence_index": location["sentence_index"] if location else "",
            "gold_reference_ids": ",".join(map(str, row["reference_ids"])),
            "selected_evidence_id": location["evidence_id"] if location else "",
            "old_sentence": row["old"], "silver_sentence": row["replacement"],
            "baseline_sentence": prior["predicted"]["replacement"],
            "recheck_phrase": (result["answer"] or {}).get("phrase") or "",
            "recheck_status": result["status"],
            "recheck_full_used": "baseline" if fallback else "recheck",
            "baseline_exact": result["baseline_exact"],
            "recheck_exact_with_fallback": (result["baseline_exact"] if fallback
                                            else result["recheck_exact"]),
            "baseline_complete": complete, "baseline_primary": primary,
            "recheck_complete": new_complete,
            "recheck_primary": new_primary,
            "review_rationale": rationale,
            "selected_evidence_excerpt": (
                row["evidence_items"][location["evidence_id"]][:900]
                if location else ""),
        })
    counts = Counter()
    for record in records:
        if record["selected_sentence_index"] != record["gold_sentence_index"]:
            counts["wrong_sentence"] += 1
        elif str(record["selected_evidence_id"]) not in record["gold_reference_ids"].split(","):
            counts["noncited_evidence_on_target_sentence"] += 1
        for kind in ("complete", "primary"):
            for variant in ("baseline", "recheck"):
                counts[f"{variant}_{kind}_{record[f'{variant}_{kind}']}"] += 1
    baseline_f1 = sum(r["baseline_edit_f1"] for r in saved) / count
    fallback_f1 = sum((r["recheck_edit_f1"] if r["status"] == "valid"
                       else r["baseline_edit_f1"]) for r in saved) / count
    summary = {"n": count, "reported": reported,
               "corrected_fallback": {
                   "exact": sum(r["recheck_exact_with_fallback"] for r in records),
                   "changed": sum(r["status"] == "valid" and
                                  r["baseline_full"] != r["recheck_full"] for r in saved),
                   "mean_edit_f1": fallback_f1,
                   "baseline_mean_edit_f1": baseline_f1},
               "retrospective_single_reviewer": dict(counts),
               "warning": "Semantic labels are retrospective single-reviewer judgments with unclear cases. Not an independent or factual-support benchmark."}
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v34_bundle", type=Path)
    parser.add_argument("v31_bundle", type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.v34_bundle, args.v31_bundle, args.csv,
                             args.summary), ensure_ascii=False, indent=2))
