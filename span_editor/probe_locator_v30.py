"""Probe evidence-aware pair retrieval and bounded span expansion on frozen data."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
import math
from pathlib import Path
import re

from span_editor.common import sha256
from span_editor.evaluate_generator_v26 import checkpoint_file
from span_editor.evaluate_v2 import inference_view
from span_editor.locator import locate_sentence_candidates
from span_editor.probe_candidates_v24 import inspect
from span_editor.rank_candidates_v22 import silver_reachable
from span_editor.validate_locator_v25 import locator_protocol, select_frozen_rows


WORDS = re.compile(r"[\w]+", re.UNICODE)
STOP = {"the", "a", "an", "and", "or", "of", "in", "on", "for", "to", "as",
        "is", "was", "are", "were", "by", "with", "from", "at", "it", "he",
        "she", "his", "her", "their", "this", "that", "who", "which"}
SPAN_KEYS = ("sentence_index", "start", "end", "evidence_id")


def terms(text):
    return {x for x in WORDS.findall(text.casefold().replace("_", " "))
            if len(x) > 2 and x not in STOP}


def pair_score(sentence, item):
    st = terms(sentence)
    et = terms(item)
    title = terms(item.split(" ", 1)[0])
    overlap = st & et
    title_overlap = st & title
    fuzzy = sum(max((SequenceMatcher(None, a, b).ratio() for b in title),
                    default=0) >= 0.82 for a in st if len(a) >= 5)
    numbers = {x for x in WORDS.findall(sentence) if x.isdigit()}
    return (len(overlap) / math.sqrt(max(1, len(st))) +
            2.5 * len(title_overlap) + 0.8 * fuzzy +
            0.5 * len(numbers & {x for x in WORDS.findall(item) if x.isdigit()}))


def lexical_pairs(source, existing, limit=6):
    """Rank sentence/evidence pairs using deployment fields only."""
    seen = {(c["sentence_index"], c["evidence_id"]) for c in existing}
    choices = []
    for i, sentence in enumerate(source["source_sentences"]):
        for e, item in enumerate(source["evidence_items"]):
            if item and (i, e) not in seen:
                choices.append((pair_score(sentence, item), i, e))
    choices.sort(key=lambda x: (-x[0], x[1], x[2]))
    out, used_sentences = [], set()
    # First cover other plausible sentences, then fill by score.
    for _, i, e in choices:
        if i not in used_sentences:
            out.append({"sentence_index": i, "evidence_id": e})
            used_sentences.add(i)
        if len(out) == min(3, limit):
            break
    chosen = {(c["sentence_index"], c["evidence_id"]) for c in out}
    for _, i, e in choices:
        if len(out) == limit:
            break
        if (i, e) not in chosen:
            out.append({"sentence_index": i, "evidence_id": e})
            chosen.add((i, e))
    return out


def expand_spans(source, candidates, max_chars=80):
    """Widen proposed spans to nearby word boundaries, without a target."""
    expanded, seen = [], {tuple(c[k] for k in SPAN_KEYS) for c in candidates}
    for rank, c in enumerate(candidates):
        old = source["source_sentences"][c["sentence_index"]]
        words = list(re.finditer(r"\S+", old))
        covered = [j for j, word in enumerate(words)
                   if word.end() > c["start"] and word.start() < c["end"]]
        if not covered:
            continue
        first, last = covered[0], covered[-1]
        for left, right in ((0, 1), (1, 0), (1, 1), (0, 2), (2, 0),
                            (2, 2), (0, 4), (4, 0), (4, 4), (8, 0), (0, 8)):
            a = words[max(0, first - left)].start()
            b = words[min(len(words) - 1, last + right)].end()
            key = (c["sentence_index"], a, b, c["evidence_id"])
            if 0 < b - a <= max_chars and key not in seen:
                seen.add(key)
                expanded.append({"origin": "v30_boundary_expansion",
                                 "parent_rank": rank, "sentence_index": c["sentence_index"],
                                 "start": a, "end": b, "evidence_id": c["evidence_id"]})
    expanded.sort(key=lambda c: (c["end"] - c["start"], c["parent_rank"],
                                 c["sentence_index"], c["start"], c["evidence_id"]))
    return expanded


def row_probe(row, saved, model, tokenizer, max_length, torch, new_pairs):
    source = inference_view(row)
    baseline = saved["candidate_pool"]
    pairs = lexical_pairs(source, baseline, new_pairs)
    generated = []
    for pair in pairs:
        local = {**source, "evidence": source["evidence_items"][pair["evidence_id"]]}
        for span in locate_sentence_candidates(
                model, tokenizer, local, pair["sentence_index"], torch,
                max_length=max_length, top_k=3):
            if span["end"] - span["start"] <= 80:
                generated.append({"origin": "v30_lexical_pair", **span,
                                  "evidence_id": pair["evidence_id"]})
    pool, seen = [], set()
    for c in baseline + generated:
        key = tuple(c[k] for k in SPAN_KEYS)
        if key not in seen:
            seen.add(key)
            pool.append(c)
    original_count = len(pool)
    pool.extend(expand_spans(source, pool))
    budgets = (8, 16, 32, 64, 128)
    hit = {str(b): any(silver_reachable(row, c) for c in pool[:b])
           for b in budgets}
    return {"id": row["id"], "baseline": inspect(row, baseline),
            "retrieved_pairs": pairs, "new_locator_candidates": len(generated),
            "pool_before_expansion": inspect(row, pool[:original_count]),
            "pool_after_expansion": inspect(row, pool),
            "budget_reachable": hit,
            "augmented_candidates": pool}


def summarize(rows, target):
    return {"role": "v30_frozen_locator_recall_probe", "n": len(rows),
            "target_n": target,
            "baseline_joint_reachable": sum(x["baseline"]["joint_reachable"] for x in rows),
            "new_pair_joint_reachable": sum(x["pool_before_expansion"]["joint_reachable"] for x in rows),
            "expanded_joint_reachable": sum(x["pool_after_expansion"]["joint_reachable"] for x in rows),
            "budget_reachable": {str(b): sum(x["budget_reachable"][str(b)] for x in rows)
                                 for b in (8, 16, 32, 64, 128)},
            "recovered_ids": [x["id"] for x in rows if not x["baseline"]["joint_reachable"]
                              and x["pool_after_expansion"]["joint_reachable"]],
            "remaining_failure_reasons": dict(Counter(
                x["pool_after_expansion"]["reason"] for x in rows
                if not x["pool_after_expansion"]["joint_reachable"])),
            "warning": "Silver location/citation upper bound only; no replacement generated or factual support established."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "inspected_predictions", "v28_predictions",
                 "qwen_predictions", "v2_locator", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=100)
    ap.add_argument("--stop-after", type=int, default=30)
    ap.add_argument("--new-pairs", type=int, default=6)
    args = ap.parse_args()
    if not 1 <= args.stop_after <= args.max_rows <= 100 or not 1 <= args.new_pairs <= 12:
        ap.error("invalid row or pair budget")
    frozen = select_frozen_rows(args.data, args.split, args.inspected_predictions)
    with args.v28_predictions.open(encoding="utf-8") as stream:
        v28 = [json.loads(s) for s in stream if s.strip()]
    if len(v28) != 100 or any(v28[i]["id"] != frozen[i]["id"] or
                                v28[i]["source"] != frozen[i]["source"]
                                for i in range(100)):
        ap.error("V28 rows do not match frozen development")
    v28_protocol = json.loads((args.v28_predictions.parent / "protocol.json").read_text(encoding="utf-8"))
    qwen_protocol = args.qwen_predictions.parent / "protocol.json"
    if v28_protocol.get("v26_protocol_sha256") != sha256(qwen_protocol):
        ap.error("V28 was not paired with this Qwen baseline")
    qwen_meta = json.loads(qwen_protocol.read_text(encoding="utf-8"))
    locator = locator_protocol(args.v2_locator, "evidence_item_span_locator_v2", sha256(args.data))
    locator_hash = sha256(checkpoint_file(args.v2_locator, "model"))
    if qwen_meta.get("locator_weights_sha256", {}).get("v2") != locator_hash:
        ap.error("V2 locator weights differ from V28's saved baseline")
    protocol = {"role": "v30_frozen_locator_recall_probe",
                "ids": [r["id"] for r in frozen[:args.max_rows]],
                "dev_sha256": sha256(args.data),
                "v28_predictions_sha256": sha256(args.v28_predictions),
                "qwen_protocol_sha256": sha256(qwen_protocol),
                "v2_locator_weights_sha256": locator_hash,
                "v2_locator_protocol_sha256": sha256(args.v2_locator.parent / "protocol.json"),
                "new_pairs": args.new_pairs,
                "code_sha256": sha256(Path(__file__))}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.is_file() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output protocol differs; use a new directory")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    row_dir = args.output / "completed_rows"
    row_dir.mkdir(exist_ok=True)
    pending = [i for i in range(args.stop_after)
               if not (row_dir / f"{i:04d}.json").is_file()]
    if pending:
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        if not torch.cuda.is_available():
            ap.error("CUDA GPU required")
        tokenizer = AutoTokenizer.from_pretrained(args.v2_locator, use_fast=True)
        model = AutoModelForQuestionAnswering.from_pretrained(args.v2_locator).cuda().eval()
        for i in pending:
            result = row_probe(frozen[i], v28[i], model, tokenizer,
                               locator["max_length"], torch, args.new_pairs)
            temp = row_dir / f"{i:04d}.json.tmp"
            temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temp.replace(row_dir / f"{i:04d}.json")
            print(f"V30 LOCATOR {i+1}/{args.stop_after} "
                  f"old={result['baseline']['joint_reachable']} "
                  f"new={result['pool_after_expansion']['joint_reachable']}", flush=True)
    saved = [json.loads((row_dir / f"{i:04d}.json").read_text(encoding="utf-8"))
             for i in range(args.stop_after)]
    if [x["id"] for x in saved] != [r["id"] for r in frozen[:args.stop_after]]:
        ap.error("resume IDs differ")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for x in saved:
            stream.write(json.dumps(x, ensure_ascii=False) + "\n")
    report = summarize(saved, args.max_rows)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
