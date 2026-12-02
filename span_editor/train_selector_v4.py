"""Cross-fit the evidence selector, then train a deployment selector on all train rows.

The out-of-fold predictions are used to train the v4 generator under the
selector's real error distribution. No row is scored by a selector trained on it.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from span_editor.common import ranked, sha256, write_json
from span_editor.train_selector import build_examples, rank_pairs
from span_editor.v4_data import load


def fold_for(identifier, folds):
    return int.from_bytes(hashlib.sha256(str(identifier).encode()).digest()[:8], "big") % folds


def complete_checkpoint(path):
    def nonempty(name):
        file = path / name
        return file.is_file() and file.stat().st_size > 0

    return (path.is_dir() and nonempty("trainer_state.json") and
            nonempty("optimizer.pt") and nonempty("scheduler.pt") and
            any(nonempty(name) for name in
                ("model.safetensors", "pytorch_model.bin")))


def latest_checkpoint(*directories):
    candidates = []
    for directory in directories:
        for path in directory.glob("checkpoint-*"):
            try:
                step = int(path.name.rsplit("-", 1)[-1])
            except ValueError:
                continue
            if complete_checkpoint(path):
                candidates.append((step, path))
    return max(candidates, key=lambda item: item[0], default=(0, None))[1]


def train_one(rows, model_name, destination, scratch_state, epochs, seed,
              max_length, negatives, wrong_sentences, cache_dir):
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments,
                              set_seed)

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True,
                                               cache_dir=str(cache_dir))
    examples, positive, negative = build_examples(
        tokenizer, rows, max_length, negatives, wrong_sentences)
    if not positive or not negative:
        raise ValueError("selector needs both positive and negative pairs")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, cache_dir=str(cache_dir))
    settings = TrainingArguments(
        output_dir=str(scratch_state),
        num_train_epochs=epochs, per_device_train_batch_size=8,
        gradient_accumulation_steps=2, learning_rate=3e-5,
        weight_decay=0.01, warmup_ratio=0.05, logging_steps=100,
        save_strategy="steps", save_steps=1000, save_total_limit=1,
        report_to="none", remove_unused_columns=False,
        seed=seed, bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported())
    trainer = Trainer(model=model, args=settings, train_dataset=examples,
                      data_collator=DataCollatorWithPadding(tokenizer),
                      processing_class=tokenizer)
    print(f"TRAIN SELECTOR V4: {len(rows)} rows, {len(examples)} pairs", flush=True)
    # Earlier v4 packages wrote checkpoints into the course workspace.
    # A complete old checkpoint can still be resumed while new saves go to
    # scratch; a half-written checkpoint is deliberately ignored.
    checkpoint = latest_checkpoint(scratch_state, destination / "trainer_state")
    resume = str(checkpoint) if checkpoint else None
    if resume:
        print(f"RESUME SELECTOR V4: {resume}", flush=True)
    metrics = trainer.train(resume_from_checkpoint=resume).metrics
    destination.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(destination / "model"))
    tokenizer.save_pretrained(str(destination / "model"))
    write_json(destination / "train_metrics.json", metrics)
    del trainer, model, examples
    torch.cuda.empty_cache()


def load_one(path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(path), use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(path)).to("cuda").eval()
    return model, tokenizer


def remove_completed_temporary(path, output):
    resolved = path.resolve()
    if resolved == output.resolve() or not resolved.is_relative_to(output.resolve()):
        raise ValueError("refusing to clean outside selector output")
    if path.exists():
        shutil.rmtree(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="FacebookAI/roberta-base")
    parser.add_argument("--max-train-rows", type=int, default=50000)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--top-sentences", type=int, default=4)
    parser.add_argument("--top-pairs", type=int, default=6)
    parser.add_argument("--negatives", type=int, default=3)
    parser.add_argument("--wrong-sentences", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=Path,
                        default=Path("/tmp/revproof_selector_v4_cache"))
    parser.add_argument("--scratch-root", type=Path,
                        default=Path("/tmp/revproof_selector_v4_state"))
    args = parser.parse_args()
    if min(args.max_train_rows, args.epochs, args.max_length,
           args.top_sentences, args.top_pairs) < 1 or args.folds < 2:
        parser.error("invalid training limits")
    rows = ranked(load(args.train, "train"))[:args.max_train_rows]
    dev = load(args.dev, "dev")
    if {r["id"] for r in rows} & {r["id"] for r in dev}:
        parser.error("train/dev ID overlap")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    protocol = {"role": "crossfit_sentence_evidence_selector_v4",
                "train_sha256": sha256(args.train), "dev_sha256": sha256(args.dev),
                "model": args.model, "selected_train_ids": [r["id"] for r in rows],
                "folds": args.folds, "epochs": args.epochs,
                "max_length": args.max_length, "top_sentences": args.top_sentences,
                "top_pairs": args.top_pairs, "negatives": args.negatives,
                "wrong_sentences": args.wrong_sentences, "seed": args.seed}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        parser.error("selector output has a different protocol")
    write_json(protocol_file, protocol)
    for fold in range(args.folds):
        held = [r for r in rows if fold_for(r["id"], args.folds) == fold]
        fitted = [r for r in rows if fold_for(r["id"], args.folds) != fold]
        destination = args.output / f"fold_{fold}"
        scratch_state = args.scratch_root / f"fold_{fold}" / "trainer_state"
        model_path = destination / "model"
        predictions = destination / "predictions.jsonl"
        if predictions.is_file():
            existing = [json.loads(line) for line in predictions.open(encoding="utf-8")]
            if [x["id"] for x in existing] != [x["id"] for x in held]:
                parser.error(f"fold {fold} predictions do not match selected IDs")
            print(f"RESUME SELECTOR V4: fold {fold} already predicted", flush=True)
            remove_completed_temporary(destination / "trainer_state", args.output)
            remove_completed_temporary(model_path, args.output)
            remove_completed_temporary(scratch_state, args.scratch_root)
            continue
        if not (model_path / "config.json").is_file():
            train_one(fitted, args.model, destination, scratch_state,
                      args.epochs, args.seed + fold,
                      args.max_length, args.negatives, args.wrong_sentences,
                      args.cache_dir)
        model, tokenizer = load_one(model_path)
        temporary = predictions.with_suffix(".jsonl.part")
        with temporary.open("w", encoding="utf-8") as stream:
            for n, row in enumerate(held, 1):
                pairs = rank_pairs(model, tokenizer, row, torch,
                                   args.top_sentences, args.top_pairs,
                                   args.max_length)
                stream.write(json.dumps({"id": row["id"], "fold": fold,
                                         "pairs": pairs}, ensure_ascii=False) + "\n")
                if n == 1 or n % 100 == 0 or n == len(held):
                    print(f"OOF SELECTOR V4: fold={fold}, {n}/{len(held)}", flush=True)
        temporary.replace(predictions)
        del model, tokenizer
        torch.cuda.empty_cache()
        remove_completed_temporary(destination / "trainer_state", args.output)
        remove_completed_temporary(model_path, args.output)
        remove_completed_temporary(scratch_state, args.scratch_root)
    seen = {}
    for fold in range(args.folds):
        with (args.output / f"fold_{fold}" / "predictions.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if item["id"] in seen:
                    raise ValueError("duplicate out-of-fold ID")
                seen[item["id"]] = item
    if set(seen) != {r["id"] for r in rows}:
        raise ValueError("missing out-of-fold predictions")
    with (args.output / "oof_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(seen[row["id"]], ensure_ascii=False) + "\n")
    full = args.output / "full"
    full_scratch = args.scratch_root / "full" / "trainer_state"
    if not (full / "model" / "config.json").is_file():
        train_one(rows, args.model, full, full_scratch,
                  args.epochs, args.seed + args.folds,
                  args.max_length, args.negatives, args.wrong_sentences,
                  args.cache_dir)
    remove_completed_temporary(full / "trainer_state", args.output)
    remove_completed_temporary(full_scratch, args.scratch_root)
    print(json.dumps({"oof_rows": len(seen), "full_selector": str(full / "model"),
                      "oof_file": str(args.output / "oof_predictions.jsonl")},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
