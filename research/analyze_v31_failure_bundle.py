"""Read-only audit of the frozen V31 bundle. Gold is used only for analysis."""

import argparse
from collections import Counter
import csv
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import tarfile

from span_editor.focused_v19 import replacement_for_window
from span_editor.rank_candidates_v22 import silver_reachable


STOP = set("a an the of in on at for to and or by as is was are were from "
           "with who that this his her its it he she they".split())


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def read_member(archive, suffix):
    members = [m for m in archive if m.name.endswith(suffix)]
    if len(members) != 1:
        raise ValueError(f"expected one archive member ending in {suffix}")
    return [json.loads(line) for line in archive.extractfile(members[0]) if line.strip()]


def records(qwen, v28, v31):
    result = []
    selected = qwen.get("selected_candidate")
    if selected:
        match = next((t for t in qwen["trials"] if all(
            t.get(k) == selected[k] for k in
            ("sentence_index", "start", "end", "evidence_id"))), None)
        answer = match.get("answer") if match else None
        result.append(("qwen", selected, qwen["predicted"].get("phrase"),
                       qwen["predicted"].get("full"),
                       answer.get("mean_token_logprob") if answer else None))
    for item in v28["new_trials"]:
        answer = item.get("answer")
        pred = item.get("prediction")
        result.append(("v28", item["candidate"],
                       answer.get("phrase") if answer else None,
                       pred.get("full") if pred else None,
                       answer.get("mean_token_logprob") if answer else None))
    for item in v31["new_trials"]:
        answer = item.get("answer")
        result.append(("v31", item["candidate"],
                       answer.get("phrase") if answer else None,
                       item.get("full"),
                       answer.get("mean_token_logprob") if answer else None))
    return result


def audit(archive_path, csv_path, selected_path):
    with tarfile.open(archive_path, "r:gz") as archive:
        dev = {r["id"]: r for r in read_member(archive, "span_dev_v2.jsonl")}
        qwen = read_member(archive, "baseline_validation300/predictions.jsonl")
        v28 = read_member(archive, "v28_multiloc_validation100/predictions.jsonl")
        v30 = read_member(archive, "v30_locator_recall100/predictions.jsonl")
        v31 = read_member(archive, "v31_new_locations100/predictions.jsonl")
    if (len(qwen) != 300 or len(v28) != 100 or len(v30) != 100 or len(v31) != 100):
        raise ValueError("unexpected frozen cohort size")
    counts = Counter()
    review = []
    selected_rows = []
    for q, a, b, c in zip(qwen[:100], v28, v30, v31):
        if len({q["id"], a["id"], b["id"], c["id"]}) != 1:
            raise ValueError("unpaired prediction IDs")
        row = dev[q["id"]]
        proposals = records(q, a, c)
        reachable = [(origin, loc, phrase, full) for origin, loc, phrase, full, _ in proposals
                     if silver_reachable(row, loc)]
        exact = any(full == row["gold"] for _, _, _, full, _ in proposals)
        if exact != c["union_exact"]:
            raise ValueError(f"V31 union mismatch: {row['id']}")
        counts["articles"] += 1
        counts["qwen_exact"] += q["predicted"]["full"] == row["gold"]
        counts["v28_union_exact"] += a["union_exact"]
        counts["v31_union_exact"] += exact
        counts["tested_location_reachable"] += bool(reachable)
        counts["full_v30_pool_reachable"] += b["pool_after_expansion"]["joint_reachable"]
        scored = [p for p in proposals if p[3] and p[4] is not None]
        if scored:
            winner = max(scored, key=lambda p: p[4])
            success = winner[3] == row["gold"]
            baseline = q["predicted"]["full"] == row["gold"]
            counts["max_logprob_exact"] += success
            counts["max_logprob_gain"] += success and not baseline
            counts["max_logprob_loss"] += baseline and not success
            selected_rows.append({
                "id": row["id"], "source": row["source"],
                "selected_full": winner[3], "selected_origin": winner[0],
                "selected_mean_token_logprob": winner[4],
                "gold": row["gold"], "full_exact": success,
            })
        novel = words(row["new_span"]) - words(row["old_span"]) - STOP
        cited = words(" ".join(row["evidence_items"][i] for i in row["reference_ids"]))
        absent = novel - cited
        counts["all_cited_evidence_token_gap"] += bool(absent)
        counts["exact_with_evidence_token_gap"] += exact and bool(absent)
        if exact:
            continue
        if not reachable:
            counts["not_exact_unreachable"] += 1
            continue
        counts["not_exact_reachable"] += 1
        variants = []
        for origin, loc, phrase, full in reachable:
            expected = replacement_for_window(
                row["source_sentences"][loc["sentence_index"]],
                row["replacement"], loc["start"], loc["end"], 80)
            if phrase and expected:
                similarity = SequenceMatcher(None, norm(phrase), norm(expected)).ratio()
                variants.append((similarity, origin, loc, phrase, expected, full))
        best = max(variants, key=lambda x: x[0]) if variants else None
        if best:
            counts["reachable_best_phrase_similarity_ge_0_8"] += best[0] >= 0.8
            counts["reachable_best_phrase_similarity_ge_0_9"] += best[0] >= 0.9
            counts["reachable_normalized_full_exact"] += any(
                norm(v[5]) == norm(row["gold"]) for v in variants)
        loc = best[2] if best else reachable[0][1]
        review.append({
            "id": row["id"], "old_span": row["old_span"],
            "silver_new_span": row["new_span"],
            "best_generated_phrase": best[3] if best else "",
            "best_expected_phrase_for_window": best[4] if best else "",
            "best_similarity": round(best[0], 3) if best else "",
            "best_origin": best[1] if best else "",
            "cited_evidence_new_tokens_absent": ", ".join(sorted(absent)),
            "best_evidence_excerpt": row["evidence_items"][loc["evidence_id"]][:500],
            "human_semantic_review": "",
        })
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(review[0]))
        writer.writeheader()
        writer.writerows(review)
    selected_path.parent.mkdir(parents=True, exist_ok=True)
    with selected_path.open("w", encoding="utf-8") as stream:
        for item in selected_rows:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--csv", type=Path, default=Path("research/v31_reachable_failures.csv"))
    parser.add_argument("--selected", type=Path,
                        default=Path("research/v31_maxlogprob_selected.jsonl"))
    args = parser.parse_args()
    print(json.dumps(audit(args.bundle, args.csv, args.selected), indent=2))


if __name__ == "__main__":
    main()
