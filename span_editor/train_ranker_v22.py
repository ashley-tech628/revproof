"""Train an independent proposal ranker on article-disjoint train splits."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.locator_v16 import gold_span, positive_reference
from span_editor.rank_candidates_v22 import (candidate_text, rank_candidates,
                                               silver_reachable, source_hash,
                                               trainable_negative)
from span_editor.propose_train_v22 import select_ranker_edits
from span_editor.v2_data import load as load_v2


def held_article(identifier):
    return int(hashlib.sha256(str(identifier).encode()).hexdigest()[:8], 16) % 10 == 0


def gold_anchor_candidate(edit):
    """A cited silver span for TRAINING ONLY; never inserted in held pools."""
    span = gold_span(edit)
    if span is None:
        return None
    sentence_index = edit.get("edit_index", edit.get("sentence_index"))
    for evidence_id in dict.fromkeys(edit["reference_ids"]):
        if not (0 <= evidence_id < len(edit["evidence_items"]) and
                edit["evidence_items"][evidence_id] and
                positive_reference(edit, evidence_id)):
            continue
        candidate = {"sentence_index": sentence_index,
                     "start": span[0], "end": span[1],
                     "evidence_id": evidence_id, "origin": "gold_train_only"}
        if silver_reachable(edit, candidate):
            return candidate
    return None


def prepare(edits, proposals, tokenizer, max_length, gold_anchor=False):
    examples, held, counts = [], [], Counter()
    if len(edits) != len(proposals):
        raise ValueError("training edit and proposal counts differ")
    for position, (edit, saved) in enumerate(zip(edits, proposals), 1):
        if (edit["id"] != saved["id"] or
                edit.get("edit_index", edit.get("sentence_index")) != saved["edit_index"] or
                source_hash(edit) != saved["source_sha256"]):
            raise ValueError(f"proposal row {position} does not match training edit")
        candidates = saved["candidates"]
        labels = [int(silver_reachable(edit, c)) for c in candidates]
        if held_article(edit["id"]):
            held.append((edit, candidates, labels))
            counts["held_articles"] += 1
            counts["held_any_reachable"] += any(labels)
            counts["held_first_reachable"] += bool(labels and labels[0])
            continue
        positive = [i for i, label in enumerate(labels) if label]
        negative = [i for i, label in enumerate(labels)
                    if not label and trainable_negative(edit, candidates[i])]
        counts["ambiguous_unlabeled"] += sum(
            not label and not trainable_negative(edit, candidates[i])
            for i, label in enumerate(labels))
        if gold_anchor:
            if not positive:
                counts["train_missing_proposal_positive"] += 1
            if not negative:
                counts["train_missing_negative"] += 1
        anchor = gold_anchor_candidate(edit) if gold_anchor and not positive else None
        if not (positive or anchor) or not negative:
            counts["train_without_both_labels"] += 1
            continue
        # Per-edit balancing avoids the KEEP-heavy failure seen in V18.
        selected = positive[:2] + negative[:4]
        for i in selected:
            left, right = candidate_text(edit, candidates[i])
            encoded = tokenizer(left, right, truncation=True,
                                max_length=max_length)
            encoded["labels"] = labels[i]
            examples.append(encoded)
            counts["train_positive" if labels[i] else "train_negative"] += 1
        if anchor is not None:
            left, right = candidate_text(edit, anchor)
            encoded = tokenizer(left, right, truncation=True,
                                max_length=max_length)
            encoded["labels"] = 1
            examples.append(encoded)
            counts["train_positive"] += 1
            counts["gold_anchor_positive"] += 1
            counts["gold_anchor_articles"] += 1
        counts["train_articles"] += 1
    return examples, held, dict(counts)


def held_metrics(held, model, tokenizer, torch, max_length):
    counts = Counter()
    for edit, candidates, labels in held:
        if not candidates:
            continue
        by_key = {tuple(c[k] for k in ("sentence_index", "start", "end", "evidence_id")): label
                  for c, label in zip(candidates, labels)}
        ranked = rank_candidates(edit, candidates, model, tokenizer, torch,
                                 max_length=max_length)
        first = ranked[0]
        key = tuple(first[k] for k in ("sentence_index", "start", "end", "evidence_id"))
        counts["n"] += 1
        counts["pool_reachable"] += any(labels)
        counts["original_top1_reachable"] += bool(labels[0])
        counts["original_top4_reachable"] += any(labels[:4])
        counts["ranked_top1_reachable"] += by_key[key]
        counts["corrected_vs_original"] += bool(by_key[key]) and not labels[0]
        counts["regressed_vs_original"] += bool(labels[0]) and not by_key[key]
        counts["ranked_top4_reachable"] += any(by_key[tuple(c[k] for k in
            ("sentence_index", "start", "end", "evidence_id"))] for c in ranked[:4])
    return dict(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("v2_train", "v2_dev", "v10_train", "v10_dev",
                 "proposals", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--model", default="FacebookAI/roberta-base")
    ap.add_argument("--v16-v2-rows", type=int, default=2000)
    ap.add_argument("--v16-v10-edits", type=int, default=3000)
    ap.add_argument("--max-ranker-edits", type=int, default=5000)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--gold-anchor", action="store_true",
                    help="add a cited silver span only to training articles lacking a positive proposal")
    args = ap.parse_args()
    if min(args.v16_v2_rows, args.v16_v10_edits,
           args.max_ranker_edits, args.max_length, args.epochs) < 1:
        ap.error("limits must be positive")
    manifest_file = args.proposals.with_suffix(".manifest.json")
    if not args.proposals.is_file() or not manifest_file.is_file():
        ap.error("complete training proposals and manifest are required")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if (manifest.get("role") != "train_inference_candidate_pool_v22" or
            manifest["v16_v2_rows"] != args.v16_v2_rows or
            manifest["v16_v10_edits"] != args.v16_v10_edits or
            manifest["max_ranker_edits"] != args.max_ranker_edits or
            manifest["data_sha256"] != {str(p): sha256(p) for p in
                (args.v2_train, args.v2_dev, args.v10_train, args.v10_dev)}):
        ap.error("training proposals were made with different inputs")
    edits = select_ranker_edits(args.v2_train, args.v10_train,
                                args.max_ranker_edits,
                                args.v16_v2_rows, args.v16_v10_edits)
    dev_ids = {r["id"] for r in load_v2(args.v2_dev, "dev")}
    dev_ids.update(r["id"] for r in map(json.loads,
                   args.v10_dev.open(encoding="utf-8")))
    if any(edit["id"] in dev_ids for edit in edits):
        ap.error("training and development article IDs overlap")
    saved = [json.loads(line) for line in args.proposals.open(encoding="utf-8")
             if line.strip()]
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    examples, held, counts = prepare(edits, saved, tokenizer, args.max_length,
                                     gold_anchor=args.gold_anchor)
    if counts.get("train_positive", 0) < 100 or counts.get("train_negative", 0) < 100:
        ap.error("insufficient positive or negative train proposals")
    if counts.get("held_any_reachable", 0) < 20:
        ap.error("too few held articles with a reachable candidate")
    protocol = {"role": ("train_only_candidate_ranker_v23" if args.gold_anchor
                         else "train_only_candidate_ranker_v22"),
                "model": args.model, "proposals_sha256": sha256(args.proposals),
                "v2_dev_sha256": sha256(args.v2_dev),
                "candidate_count": manifest["max_candidates"],
                "max_length": args.max_length, "epochs": args.epochs,
                "seed": args.seed, "counts": counts,
                "warning": "Labels mean reconstructable silver edit with a cited ID; not factual support."}
    if args.gold_anchor:
        protocol["gold_anchor"] = True
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        ap.error("output directory uses a different training protocol")
    protocol_file.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)
    if args.prepare_only:
        return
    import torch
    from transformers import (AutoModelForSequenceClassification,
                              DataCollatorWithPadding, Trainer,
                              TrainingArguments, set_seed)
    if not torch.cuda.is_available():
        ap.error("CUDA GPU required")
    set_seed(args.seed)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    settings = TrainingArguments(
        output_dir=str(args.output / "trainer_state"),
        num_train_epochs=args.epochs, per_device_train_batch_size=16,
        learning_rate=2e-5, warmup_ratio=0.06, weight_decay=0.01,
        logging_steps=100, save_strategy="no", report_to="none",
        remove_unused_columns=False, seed=args.seed,
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported())
    trainer = Trainer(model=model, args=settings, train_dataset=examples,
                      data_collator=DataCollatorWithPadding(tokenizer),
                      processing_class=tokenizer)
    print(f"{'V23' if args.gold_anchor else 'V22'} TRAIN: {len(examples)} candidate examples", flush=True)
    metrics = trainer.train().metrics
    trainer.save_model(str(args.output / "model"))
    tokenizer.save_pretrained(str(args.output / "model"))
    model.cuda().eval()
    validation = held_metrics(held, model, tokenizer, torch, args.max_length)
    (args.output / "train_metrics.json").write_text(
        json.dumps({"train": metrics, "held_train_articles": validation}, indent=2),
        encoding="utf-8")
    print(json.dumps({"train": metrics, "held_train_articles": validation}, indent=2),
          flush=True)


if __name__ == "__main__":
    main()
