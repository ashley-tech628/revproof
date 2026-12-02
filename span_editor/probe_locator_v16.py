"""Measure V16 span reachability with gold and predicted evidence separately."""

import argparse
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate_v2 import inference_view
from span_editor.locator import locate_sentence_candidates, question
from span_editor.locator_v16 import gold_reachable
from span_editor.v2_augmentation import serialize_fields
from span_editor.v2_data import load


def reach(row, candidate):
    if candidate["sentence_index"] != row["edit_index"]:
        return False
    return gold_reachable(row["source_sentences"][row["edit_index"]],
                          row["replacement"], candidate["start"],
                          candidate["end"])


def locate_pairs(model, tokenizer, source, pairs, torch, max_length,
                 spans_per_pair, max_candidates, max_span_chars):
    candidates = []
    seen = set()
    for pair_rank, pair in enumerate(pairs):
        sentence_index, evidence_id = pair
        if not (0 <= sentence_index < len(source["source_sentences"]) and
                0 <= evidence_id < len(source["evidence_items"])):
            continue
        item = source["evidence_items"][evidence_id]
        if not item:
            continue
        view = {"source_sentences": source["source_sentences"],
                "evidence": serialize_fields(item)}
        if len(tokenizer(question(view), source["source_sentences"][sentence_index],
                         truncation=False).input_ids) > max_length:
            continue
        spans = locate_sentence_candidates(
            model, tokenizer, view, sentence_index, torch,
            max_length=max_length, top_k=spans_per_pair,
            max_span_tokens=32)
        for span in spans:
            if span["end"] - span["start"] > max_span_chars:
                continue
            key = (sentence_index, span["start"], span["end"])
            if key in seen:
                continue
            seen.add(key)
            candidates.append({**span, "evidence_id": evidence_id,
                               "pair_rank": pair_rank})
    candidates.sort(key=lambda x: (-x["score_above_null"],
                                   x["pair_rank"], x["sentence_index"],
                                   x["start"]))
    return candidates[:max_candidates]


def run_one(model, tokenizer, row, prior, torch, args):
    source = inference_view(row)
    predicted_pairs = list(dict.fromkeys(
        (pair["sentence_index"], pair["evidence_id"])
        for pair in prior["ranked_pairs"][:args.max_pairs]))
    predicted = locate_pairs(model, tokenizer, source, predicted_pairs,
                             torch, args.max_length, args.spans_per_pair,
                             args.max_candidates, args.max_span_chars)
    # Privileged reference IDs are used only for the oracle diagnostic.
    oracle_pairs = [(sentence_index, evidence_id)
                    for sentence_index in range(min(args.max_sentences,
                                                    len(source["source_sentences"])))
                    for evidence_id in row["reference_ids"][:2]]
    oracle = locate_pairs(model, tokenizer, source, oracle_pairs,
                          torch, args.max_length, args.spans_per_pair,
                          args.max_candidates, args.max_span_chars)
    v2 = [candidate for candidate in prior["candidates"]
          if candidate["end"] - candidate["start"] <= args.max_span_chars
          ][:args.max_candidates]
    return {"id": row["id"],
            "gold_sentence_index": row["edit_index"],
            "oracle_evidence_top1_reachable": bool(oracle and reach(row, oracle[0])),
            "oracle_evidence_any_reachable": any(reach(row, x) for x in oracle),
            "predicted_evidence_top1_reachable": bool(predicted and reach(row, predicted[0])),
            "predicted_evidence_any_reachable": any(reach(row, x) for x in predicted),
            "v2_top1_reachable": bool(v2 and reach(row, v2[0])),
            "v2_any_reachable": any(reach(row, x) for x in v2),
            "oracle_candidates": oracle, "predicted_candidates": predicted}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--v2-predictions", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=20)
    ap.add_argument("--max-pairs", type=int, default=6)
    ap.add_argument("--max-sentences", type=int, default=12)
    ap.add_argument("--max-candidates", type=int, default=8)
    ap.add_argument("--spans-per-pair", type=int, default=8)
    ap.add_argument("--max-span-chars", type=int, default=80)
    ap.add_argument("--max-length", type=int, default=512)
    args = ap.parse_args()
    if min(args.max_rows, args.max_pairs, args.max_sentences,
           args.max_candidates, args.spans_per_pair, args.max_length,
           args.max_span_chars) < 1:
        ap.error("limits must be positive")
    protocol_file = args.model_dir.parent / "protocol.json"
    if not (args.model_dir / "config.json").is_file() or not protocol_file.is_file():
        ap.error("missing trained V16 model or protocol")
    training_protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    if (training_protocol.get("role") not in {
            "expanded_evidence_span_locator_v16_pilot",
            "matched_short_evidence_span_locator_v25"} or
            training_protocol.get("v2_dev_sha256") != sha256(args.data) or
            training_protocol.get("max_length") != args.max_length):
        ap.error("development data does not match the V16 training protocol")
    prior = [json.loads(line) for line in args.v2_predictions.open(encoding="utf-8")
             if line.strip()][:args.max_rows]
    rows = {row["id"]: row for row in load(args.data, "dev")}
    if not prior or len({x["id"] for x in prior}) != len(prior):
        ap.error("empty or duplicate V2 predictions")
    for item in prior:
        row = rows.get(item["id"])
        if row is None or row["source"] != item["source"] or row["gold"] != item["gold_full"]:
            ap.error("V2 predictions do not match the development file")
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_dir).cuda().eval()
    results = []
    for position, item in enumerate(prior, 1):
        result = run_one(model, tokenizer, rows[item["id"]], item, torch, args)
        results.append(result)
        print(f"V16 PROBE {position}/{len(prior)} "
              f"predicted={result['predicted_evidence_any_reachable']} "
              f"oracle={result['oracle_evidence_any_reachable']}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    names = ("oracle_evidence_top1_reachable", "oracle_evidence_any_reachable",
             "predicted_evidence_top1_reachable", "predicted_evidence_any_reachable",
             "v2_top1_reachable", "v2_any_reachable")
    summary = {"role": "v16_short_span_reachability_probe", "n": len(results),
               "training_role": training_protocol["role"],
               "reachability": {name: sum(x[name] for x in results) for name in names},
               "model_dir": str(args.model_dir), "max_candidates": args.max_candidates,
               "max_span_chars": args.max_span_chars,
               "spans_per_pair": args.spans_per_pair,
               "warning": "This is a silver exact-splice location diagnostic, not editing accuracy."}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2),
                                               encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
