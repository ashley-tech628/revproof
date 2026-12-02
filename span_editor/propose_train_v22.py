"""Collect inference-shaped V2/V16 candidate pools on training articles."""

import argparse
import hashlib
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate_focused_v17 import candidate_pool
from span_editor.locator import locate_sentence_candidates, question
from span_editor.rank_candidates_v22 import source_hash
from span_editor.train_locator_v16 import select_training
from span_editor.train_selector import rank_pairs
from span_editor.v2_data import load as load_v2
from span_editor.v2_augmentation import serialize_fields


def locate_pairs(model, tokenizer, source, pairs, torch, max_length,
                 spans_per_pair, max_candidates, max_span_chars):
    """Use the V16 proposal rule without depending on a probe-only module."""
    candidates = []
    seen = set()
    for pair_rank, (sentence_index, evidence_id) in enumerate(pairs):
        if not (0 <= sentence_index < len(source["source_sentences"]) and
                0 <= evidence_id < len(source["evidence_items"])):
            continue
        item = source["evidence_items"][evidence_id]
        if not item:
            continue
        view = {"source_sentences": source["source_sentences"],
                "evidence": serialize_fields(item)}
        sentence = source["source_sentences"][sentence_index]
        if len(tokenizer(question(view), sentence, truncation=False).input_ids) > max_length:
            continue
        spans = locate_sentence_candidates(
            model, tokenizer, view, sentence_index, torch,
            max_length=max_length, top_k=spans_per_pair, max_span_tokens=32)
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


def select_ranker_edits(v2_path, v10_path, max_ranker_edits,
                        v16_v2_rows=2000, v16_v10_edits=3000):
    """Choose articles not used to train V2, V16, or the V21 generator."""
    excluded = {row["id"] for row in load_v2(v2_path, "train")}
    excluded.update(row["id"] for row in select_training(
        v2_path, v10_path, v16_v2_rows, v16_v10_edits))
    by_article = {}
    with Path(v10_path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train" or row.get("source_dataset") != "FRUIT-WIKI-sentence-v10":
                raise ValueError("invalid V10 training row")
            identifier = row["id"]
            if identifier in excluded:
                continue
            index = row["sentence_index"]
            key = hashlib.sha256(f"{identifier}:{index}".encode()).digest()
            if identifier not in by_article or key < by_article[identifier][0]:
                by_article[identifier] = (key, row)
    ordered = sorted(by_article.values(),
                     key=lambda item: hashlib.sha256(str(item[1]["id"]).encode()).digest())
    if len(ordered) < max_ranker_edits:
        raise ValueError(f"only {len(ordered)} independent training articles are available")
    return [item[1] for item in ordered[:max_ranker_edits]]


def propose_one(edit, selector, selector_tokenizer, v2_locator,
                v2_tokenizer, v16_locator, v16_tokenizer, torch,
                selector_length, v2_length, v16_length, max_candidates):
    source = {"source_sentences": edit["source_sentences"],
              "evidence_items": edit["evidence_items"],
              "evidence": " ".join(f"({i}) {item}" for i, item in
                                   enumerate(edit["evidence_items"]) if item)}
    pairs = rank_pairs(selector, selector_tokenizer, source, torch,
                       top_sentences=4, top_pairs=6,
                       max_length=selector_length)
    v2 = []
    for pair in pairs:
        if len(v2) >= max_candidates:
            break
        local = {**source, "evidence": source["evidence_items"][pair["evidence_id"]]}
        for span in locate_sentence_candidates(
                v2_locator, v2_tokenizer, local, pair["sentence_index"],
                torch, max_length=v2_length, top_k=3):
            v2.append({**span, "evidence_id": pair["evidence_id"]})
            if len(v2) >= max_candidates:
                break
    v16 = locate_pairs(v16_locator, v16_tokenizer, source,
                       list(dict.fromkeys((p["sentence_index"], p["evidence_id"])
                                          for p in pairs)), torch,
                       max_length=v16_length, spans_per_pair=8,
                       max_candidates=max_candidates, max_span_chars=80)
    pool = candidate_pool({"candidates": v2},
                          {"predicted_candidates": v16},
                          max_candidates, first="v2")
    return {"id": edit["id"],
            "edit_index": edit.get("edit_index", edit.get("sentence_index")),
            "source_sha256": source_hash(source), "candidates": pool}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("v2_train", "v2_dev", "v10_train", "v10_dev", "selector",
                 "v2_locator", "v16_locator", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--v16-v2-rows", type=int, default=2000)
    ap.add_argument("--v16-v10-edits", type=int, default=3000)
    ap.add_argument("--max-ranker-edits", type=int, default=5000)
    ap.add_argument("--max-candidates", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if min(args.v16_v2_rows, args.v16_v10_edits,
           args.max_ranker_edits, args.max_candidates) < 1:
        ap.error("limits must be positive")
    if args.max_candidates > 16:
        ap.error("max-candidates must be at most 16")
    for directory in (args.selector, args.v2_locator, args.v16_locator):
        if not (directory / "config.json").is_file():
            ap.error(f"missing model directory: {directory}")
    edits = select_ranker_edits(args.v2_train, args.v10_train,
                                args.max_ranker_edits,
                                args.v16_v2_rows, args.v16_v10_edits)
    dev_ids = {x["id"] for x in map(json.loads,
                    args.v2_dev.open(encoding="utf-8"))}
    dev_ids.update(x["id"] for x in map(json.loads,
                   args.v10_dev.open(encoding="utf-8")))
    if any(edit["id"] in dev_ids for edit in edits):
        ap.error("training and development article IDs overlap")
    protocol = {"role": "train_inference_candidate_pool_v22",
                "v16_v2_rows": args.v16_v2_rows,
                "v16_v10_edits": args.v16_v10_edits,
                "max_ranker_edits": args.max_ranker_edits,
                "max_candidates": args.max_candidates,
                "n": len(edits),
                "data_sha256": {str(p): sha256(p) for p in
                                (args.v2_train, args.v2_dev,
                                 args.v10_train, args.v10_dev)},
                "model_paths": {name: str(getattr(args, name)) for name in
                                ("selector", "v2_locator", "v16_locator")}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = args.output.with_suffix(".manifest.json")
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != protocol:
        ap.error("existing proposal manifest uses a different protocol")
    if args.output.exists():
        ap.error("proposal output already complete; select a new path")
    completed = []
    if partial.exists():
        if not args.resume:
            ap.error("partial output exists; pass --resume")
        completed = [json.loads(line) for line in partial.open(encoding="utf-8")
                     if line.strip()]
        if len(completed) > len(edits):
            ap.error("partial output longer than selected edits")
        for index, item in enumerate(completed):
            edit = edits[index]
            if (item["id"] != edit["id"] or
                    item["edit_index"] != edit.get("edit_index", edit.get("sentence_index")) or
                    item["source_sha256"] != source_hash(edit)):
                ap.error(f"partial row {index + 1} is not aligned")
    manifest.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    import torch
    from transformers import (AutoModelForQuestionAnswering,
                              AutoModelForSequenceClassification, AutoTokenizer)
    if not torch.cuda.is_available():
        ap.error("CUDA GPU required")
    selector_tok = AutoTokenizer.from_pretrained(args.selector, use_fast=True)
    v2_tok = AutoTokenizer.from_pretrained(args.v2_locator, use_fast=True)
    v16_tok = AutoTokenizer.from_pretrained(args.v16_locator, use_fast=True)
    selector = AutoModelForSequenceClassification.from_pretrained(args.selector).cuda().eval()
    v2_model = AutoModelForQuestionAnswering.from_pretrained(args.v2_locator).cuda().eval()
    v16_model = AutoModelForQuestionAnswering.from_pretrained(args.v16_locator).cuda().eval()
    def length(path, default):
        file = path.parent / "protocol.json"
        return json.loads(file.read_text(encoding="utf-8")).get("max_length", default) \
            if file.exists() else default
    with partial.open("a", encoding="utf-8") as stream:
        for position in range(len(completed), len(edits)):
            result = propose_one(edits[position], selector, selector_tok,
                                 v2_model, v2_tok, v16_model, v16_tok, torch,
                                 length(args.selector, 384),
                                 length(args.v2_locator, 384),
                                 length(args.v16_locator, 512),
                                 args.max_candidates)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            n = position + 1
            if n == 1 or n % 100 == 0 or n == len(edits):
                print(f"V22 PROPOSE {n}/{len(edits)} candidates={len(result['candidates'])}",
                      flush=True)
    partial.replace(args.output)
    print(f"V22 proposals complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
