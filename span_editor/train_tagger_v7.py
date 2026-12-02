"""Train a multi-span source token tagger using out-of-fold evidence pairs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256, write_json
from span_editor.tagger_v7 import encode_pair
from span_editor.v7_data import (cited_oof_pair, gold_spans,
                                 other_sentence_pair, training_rows,
                                 wrong_oof_evidence)


def make_examples(rows, oof, tokenizer, max_length, max_spans, log_every=1000):
    examples, counts = [], Counter()
    for n, row in enumerate(rows, 1):
        cited = cited_oof_pair(row, oof[row["id"]])
        if cited is None:
            counts["missing_cited_oof_pair"] += 1
            continue
        try:
            spans = gold_spans(row, tokenizer, max_spans)
        except ValueError:
            counts["unrepresentable"] += 1
            continue
        evidence = row["evidence_items"][cited["evidence_id"]]
        encoded = encode_pair(tokenizer, row["old"], evidence,
                              max_length, [(a, b) for a, b, _ in spans])
        if encoded is None:
            counts["source_or_pair_too_long"] += 1
            continue
        examples.append(encoded[0])
        counts["positive_pairs"] += 1
        counts["numeric_positive_pairs"] += bool(row["new_numbers"])
        wrong_id = wrong_oof_evidence(row, oof[row["id"]])
        if wrong_id is not None:
            wrong = encode_pair(tokenizer, row["old"],
                                row["evidence_items"][wrong_id],
                                max_length, [])
            if wrong:
                examples.append(wrong[0])
                counts["negative_same_sentence_pairs"] += 1
        negative = other_sentence_pair(row, oof[row["id"]])
        if negative:
            sentence = row["source_sentences"][negative["sentence_index"]]
            distractor = row["evidence_items"][negative["evidence_id"]]
            no_edit = encode_pair(tokenizer, sentence, distractor,
                                  max_length, [])
            if no_edit:
                examples.append(no_edit[0])
                counts["negative_sentence_pairs"] += 1
        if n == 1 or n % log_every == 0 or n == len(rows):
            print(f"ENCODE TAGGER V7: {n}/{len(rows)} {dict(counts)}", flush=True)
    return examples, dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--selector-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="FacebookAI/roberta-base")
    parser.add_argument("--max-train-rows", type=int, default=12000)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-spans", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--positive-weight", type=float, default=4.0)
    parser.add_argument("--held-every", type=int, default=10)
    parser.add_argument("--calibration-rows", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if min(args.max_train_rows, args.max_length, args.max_spans,
           args.max_steps, args.logging_steps, args.positive_weight,
           args.held_every, args.calibration_rows) <= 0:
        parser.error("training limits must be positive")
    rows, oof, selector_protocol, oof_file = training_rows(
        args.train, args.dev, args.selector_run, args.max_train_rows)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if args.held_every < 2:
        parser.error("held-every must be at least 2")
    fit_rows = [row for n, row in enumerate(rows) if n % args.held_every]
    held_rows = [row for n, row in enumerate(rows) if not n % args.held_every]
    examples, counts = make_examples(fit_rows, oof, tokenizer,
                                     args.max_length, args.max_spans)
    protocol = {"role": "v7_multispan_evidence_tagger",
                "train_sha256": sha256(args.train), "dev_sha256": sha256(args.dev),
                "selector_protocol_sha256": sha256(selector_protocol),
                "oof_sha256": sha256(oof_file), "model": args.model,
                "mask_code_sha256": sha256(Path(__file__).with_name("v7_mask.py")),
                "tagger_code_sha256": sha256(Path(__file__).with_name("tagger_v7.py")),
                "train_ids": [row["id"] for row in rows], "counts": counts,
                "fit_ids": [row["id"] for row in fit_rows],
                "held_ids": [row["id"] for row in held_rows],
                "max_length": args.max_length, "max_spans": args.max_spans,
                "max_steps": args.max_steps, "positive_weight": args.positive_weight,
                "calibration_rows": args.calibration_rows,
                "seed": args.seed,
                "warning": "Silver labels and OOF evidence are not factual support."}
    if args.prepare_only:
        write_json(args.output / "preflight.json", protocol)
        print(json.dumps(protocol["counts"], indent=2), flush=True)
        return
    if counts.get("positive_pairs", 0) < 100 or not counts.get("negative_sentence_pairs"):
        raise ValueError("insufficient positive or negative pairs")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        parser.error("output has a different training protocol")
    write_json(path, protocol)
    import torch
    from torch.nn import functional as F
    from transformers import (AutoModelForTokenClassification,
                              DataCollatorForTokenClassification, Trainer,
                              TrainingArguments, set_seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    set_seed(args.seed)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model, num_labels=2, id2label={0: "KEEP", 1: "EDIT"},
        label2id={"KEEP": 0, "EDIT": 1})

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False,
                         num_items_in_batch=None):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            weight = torch.tensor([1.0, args.positive_weight],
                                  device=outputs.logits.device)
            loss = F.cross_entropy(outputs.logits.reshape(-1, 2),
                                   labels.reshape(-1), weight=weight,
                                   ignore_index=-100)
            return (loss, outputs) if return_outputs else loss

    bf16 = torch.cuda.is_bf16_supported()
    settings = TrainingArguments(
        output_dir=str(args.output / "trainer_state"), max_steps=args.max_steps,
        per_device_train_batch_size=8, gradient_accumulation_steps=1,
        learning_rate=2e-5, warmup_ratio=0.05, weight_decay=0.01,
        logging_steps=args.logging_steps, save_strategy="no", report_to="none",
        remove_unused_columns=False, seed=args.seed, bf16=bf16, fp16=not bf16)
    trainer = WeightedTrainer(model=model, args=settings, train_dataset=examples,
                              data_collator=DataCollatorForTokenClassification(tokenizer),
                              processing_class=tokenizer)
    print(f"TRAIN TAGGER V7: {len(examples)} pairs, {args.max_steps} steps", flush=True)
    metrics = trainer.train().metrics
    trainer.save_model(str(args.output / "model"))
    tokenizer.save_pretrained(str(args.output / "model"))
    write_json(args.output / "train_metrics.json", metrics)
    from span_editor.calibrate_tagger_v7 import calibrate
    calibration = calibrate(model.eval(), tokenizer, held_rows[:args.calibration_rows],
                            oof, args.max_length, args.max_spans, torch)
    write_json(args.output / "calibration.json", calibration)
    print(json.dumps(calibration, indent=2), flush=True)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
