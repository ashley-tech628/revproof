"""Frozen, article-disjoint 300-row candidate-coverage validation."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate_focused_v17 import candidate_pool
from span_editor.evaluate_v2 import inference_view
from span_editor.locator import locate_sentence_candidates
from span_editor.probe_candidates_v24 import inspect, summarize
from span_editor.probe_locator_v16 import locate_pairs
from span_editor.train_selector import rank_pairs
from span_editor.v2_data import load


BUDGETS = (4, 8, 16, 24)


def select_frozen_rows(data, split, inspected_predictions):
    manifest = json.loads(split.read_text(encoding="utf-8"))
    if (manifest.get("role") != "frozen_v25_development_split" or
            manifest.get("dev_sha256") != sha256(data) or
            manifest.get("seen100_predictions_sha256") != sha256(inspected_predictions)):
        raise ValueError("frozen split does not match development inputs")
    rows = load(data, "dev")
    by_id = {row["id"]: row for row in rows}
    with inspected_predictions.open(encoding="utf-8") as stream:
        seen = {json.loads(line)["id"] for line in stream if line.strip()}
    chosen = manifest["validation_ids"]
    reserved = manifest["reserved_final_ids"]
    if (len(chosen) != 300 or len(reserved) != 682 or len(seen) != 100 or
            len(by_id) != len(rows) or
            len(set(chosen) | set(reserved) | seen) != len(rows) or
            set(chosen) & (set(reserved) | seen) or
            any(i not in by_id for i in chosen)):
        raise ValueError("frozen development IDs overlap or are incomplete")
    return [by_id[i] for i in chosen]


def locator_protocol(model_dir, expected_role, dev_hash):
    model_file = model_dir / "config.json"
    protocol_file = model_dir.parent / "protocol.json"
    if not model_file.is_file() or not protocol_file.is_file():
        raise ValueError(f"missing model or protocol: {model_dir}")
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    if (protocol.get("role") != expected_role or
            protocol.get("v2_dev_sha256", protocol.get("dev_sha256")) != dev_hash):
        raise ValueError(f"wrong model role or development hash: {model_dir}")
    return protocol


def v2_candidates(selector, selector_tok, v2_model, v2_tok, source,
                  torch, selector_length, v2_length):
    pairs = rank_pairs(selector, selector_tok, source, torch,
                       top_sentences=4, top_pairs=6,
                       max_length=selector_length)
    candidates = []
    for pair in pairs:
        local = {**source,
                 "evidence": source["evidence_items"][pair["evidence_id"]]}
        for span in locate_sentence_candidates(
                v2_model, v2_tok, local, pair["sentence_index"], torch,
                max_length=v2_length, top_k=3):
            candidates.append({**span, "evidence_id": pair["evidence_id"]})
            if len(candidates) == 8:
                return pairs, candidates
    return pairs, candidates


def evaluate_row(row, models, tokenizers, lengths, torch):
    source = inference_view(row)
    pairs, v2 = v2_candidates(models["selector"], tokenizers["selector"],
                              models["v2"], tokenizers["v2"], source, torch,
                              lengths["selector"], lengths["v2"])
    pair_ids = list(dict.fromkeys((p["sentence_index"], p["evidence_id"])
                                  for p in pairs))
    proposals = {}
    for name in ("old", "new"):
        proposals[name] = locate_pairs(
            models[name], tokenizers[name], source, pair_ids, torch,
            max_length=lengths[name], spans_per_pair=8,
            max_candidates=16, max_span_chars=80)
    views = {str(k): {name: inspect(row, candidate_pool(
        {"candidates": v2}, {"predicted_candidates": proposals[name]},
        k, first="v2")) for name in ("old", "new")}
        for k in BUDGETS}
    return {"id": row["id"], "views": views,
            "pair_count": len(pairs), "v2_candidates": v2,
            "old_candidates": proposals["old"],
            "new_candidates": proposals["new"]}


def summarize_results(results):
    budgets = {}
    for k in BUDGETS:
        old = [r["views"][str(k)]["old"] for r in results]
        new = [r["views"][str(k)]["new"] for r in results]
        gains = sum(a["joint_reachable"] and not b["joint_reachable"]
                    for a, b in zip(new, old))
        losses = sum(b["joint_reachable"] and not a["joint_reachable"]
                     for a, b in zip(new, old))
        budgets[str(k)] = {"old_reachable": sum(x["joint_reachable"] for x in old),
                           "new_reachable": sum(x["joint_reachable"] for x in new),
                           "gains": gains, "losses": losses,
                           "old_reasons": summarize(old)["mutually_exclusive_reasons"],
                           "new_reasons": summarize(new)["mutually_exclusive_reasons"]}
    return {"n": len(results), "budgets": budgets}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "split", "inspected_predictions", "selector",
                "v2_locator", "old_locator", "new_locator", "output"):
        ap.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    args = ap.parse_args()
    try:
        rows = select_frozen_rows(args.data, args.split, args.inspected_predictions)
        dev_hash = sha256(args.data)
        dirs = {"selector": args.selector, "v2": args.v2_locator,
                "old": args.old_locator, "new": args.new_locator}
        roles = {"selector": "reference_supervised_sentence_evidence_selector",
                 "v2": "evidence_item_span_locator_v2",
                 "old": "expanded_evidence_span_locator_v16_pilot",
                 "new": "matched_short_evidence_span_locator_v25"}
        protocols = {name: locator_protocol(path, roles[name], dev_hash)
                     for name, path in dirs.items()}
    except ValueError as error:
        ap.error(str(error))
    protocol = {"role": "frozen_v25_locator_validation300",
                "dev_sha256": dev_hash, "split_sha256": sha256(args.split),
                "model_protocol_sha256": {name: sha256(path.parent / "protocol.json")
                                          for name, path in dirs.items()},
                "budgets": list(BUDGETS), "ids": [row["id"] for row in rows]}
    args.output.mkdir(parents=True, exist_ok=True)
    file = args.output / "protocol.json"
    if file.exists() and json.loads(file.read_text(encoding="utf-8")) != protocol:
        ap.error("output directory has a different validation protocol")
    file.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    row_dir = args.output / "completed_rows"
    row_dir.mkdir(exist_ok=True)
    remaining = [i for i in range(len(rows)) if not (row_dir / f"{i:04d}.json").is_file()]
    models, tokenizers = {}, {}
    if remaining:
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoModelForSequenceClassification, AutoTokenizer
        if not torch.cuda.is_available():
            ap.error("CUDA GPU required")
        for name, path in dirs.items():
            tokenizers[name] = AutoTokenizer.from_pretrained(path, use_fast=True)
            cls = (AutoModelForSequenceClassification if name == "selector"
                   else AutoModelForQuestionAnswering)
            models[name] = cls.from_pretrained(path).cuda().eval()
        lengths = {name: p["max_length"] for name, p in protocols.items()}
        for i in remaining:
            result = evaluate_row(rows[i], models, tokenizers, lengths, torch)
            temporary = row_dir / f"{i:04d}.json.tmp"
            temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temporary.replace(row_dir / f"{i:04d}.json")
            print(f"V25 VALIDATE {i + 1}/{len(rows)} "
                  f"old8={result['views']['8']['old']['joint_reachable']} "
                  f"new8={result['views']['8']['new']['joint_reachable']}", flush=True)
    results = []
    for i, row in enumerate(rows):
        item = json.loads((row_dir / f"{i:04d}.json").read_text(encoding="utf-8"))
        if item["id"] != row["id"]:
            ap.error("saved validation row has a different article ID")
        results.append(item)
    summary = {"role": protocol["role"], **summarize_results(results),
               "warning": "Frozen but same-development-split silver candidate coverage; not final editing accuracy or factual support."}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
