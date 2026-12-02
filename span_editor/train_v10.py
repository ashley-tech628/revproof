"""Train a sentence editor on the expanded, multi-edit FRUIT corpus."""

import argparse
from collections import Counter
import hashlib
import heapq
import json
import math
from pathlib import Path

from span_editor.full_edits_v10 import prompt, sha256, training_evidence
from span_editor.train_updater_v4 import IndexedJsonlDataset, encode


def select_rows(path, limit):
    heap = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("source_dataset") != "FRUIT-WIKI-sentence-v10" or row.get("split") != "train":
                raise ValueError("invalid v10 training row")
            score = int.from_bytes(hashlib.sha256(
                f"{row['id']}:{row['sentence_index']}".encode()).digest(), "big")
            item = (-score, row["id"], row["sentence_index"], row)
            if len(heap) < limit:
                heapq.heappush(heap, item)
            elif score < -heap[0][0]:
                heapq.heapreplace(heap, item)
    return [item[3] for item in sorted(heap, reverse=True)]


def prepare(rows, tokenizer, destination, max_input, max_target):
    counts = Counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as output:
        for row in rows:
            evidence = training_evidence(row)
            text = prompt(row["source_sentences"], row["sentence_index"], evidence)
            encoded = encode(tokenizer, text, row["replacement"], max_input, max_target)
            if encoded is None:
                counts["over_token_limit"] += 1
                continue
            output.write((json.dumps(encoded, separators=(",", ":")) + "\n").encode())
            counts["encoded"] += 1
            counts["numeric"] += row["numeric"]
            counts["multi_edit_article"] += row["multi_edit_article"]
            counts["with_distractor"] += len(evidence) > len(row["reference_ids"][:3])
    return dict(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", default="google/flan-t5-xl")
    ap.add_argument("--max-train-edits", type=int, default=50000)
    ap.add_argument("--max-input-length", type=int, default=1024)
    ap.add_argument("--max-target-length", type=int, default=192)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int,
                    help="Override the step count calculated from --epochs")
    ap.add_argument("--stop-after-steps", type=int)
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--logging-steps", type=int, default=50)
    ap.add_argument("--scratch-dir", type=Path, default=Path("/tmp/revproof_v10"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--resume", type=Path)
    args = ap.parse_args()
    if min(args.max_train_edits, args.max_input_length, args.max_target_length,
           args.save_steps, args.logging_steps) < 1 or args.epochs <= 0:
        ap.error("numeric limits must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        ap.error("max-steps must be positive")
    if not args.train.is_file() or not args.dev.is_file():
        ap.error("missing v10 converted train or dev data")
    rows = select_rows(args.train, args.max_train_edits)
    if not rows:
        ap.error("empty training set")
    selected_ids = {row["id"] for row in rows}
    with args.dev.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("split") != "dev" or row["id"] in selected_ids:
                ap.error("development split invalid or overlapping training IDs")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    encoded_path = args.scratch_dir / args.output.name / "encoded_train.jsonl"
    counts = prepare(rows, tokenizer, encoded_path,
                     args.max_input_length, args.max_target_length)
    steps = args.max_steps or math.ceil(args.epochs * counts.get("encoded", 0) / 4)
    if args.stop_after_steps is not None and not 1 <= args.stop_after_steps <= steps:
        ap.error("stop-after-steps must be within the planned training steps")
    protocol = {"role": "fruit_multi_edit_sentence_editor_v10",
                "model": args.model, "train_sha256": sha256(args.train),
                "dev_sha256": sha256(args.dev), "selected_edits": len(rows),
                "selected_article_ids": len(selected_ids),
                "selected_keys_sha256": hashlib.sha256(
                    ",".join(f"{r['id']}:{r['sentence_index']}" for r in rows).encode()
                    ).hexdigest(),
                "max_input_length": args.max_input_length,
                "max_target_length": args.max_target_length,
                "max_steps": steps, "planned_epochs": args.epochs,
                "effective_batch_size": 4, "seed": args.seed,
                "counts": counts,
                "warning": "Silver references and exact match are not factual support."}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / "protocol.json"
    if protocol_file.is_file() and json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        ap.error("output directory contains a different experiment")
    protocol_file.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)
    if args.prepare_only:
        return
    if counts.get("encoded", 0) < 100:
        ap.error("fewer than 100 encoded edits; inspect protocol")
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForSeq2SeqLM, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments,
                              set_seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    set_seed(args.seed)
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    base = AutoModelForSeq2SeqLM.from_pretrained(args.model,
                                                 quantization_config=quant,
                                                 device_map="auto")
    model = get_peft_model(prepare_model_for_kbit_training(base), LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q", "v"], task_type="SEQ_2_SEQ_LM"))
    model.config.use_cache = False
    model.print_trainable_parameters()
    settings = TrainingArguments(
        output_dir=str(args.scratch_dir / args.output.name / "trainer_state"),
        max_steps=steps, per_device_train_batch_size=1,
        gradient_accumulation_steps=4, learning_rate=7e-5,
        logging_steps=args.logging_steps, save_strategy="steps",
        save_steps=args.save_steps, save_total_limit=2, report_to="none",
        remove_unused_columns=False, seed=args.seed, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=bf16,
        fp16=not bf16, optim="paged_adamw_8bit")
    class StopAtStep(TrainerCallback):
        def on_step_end(self, arguments, state, control, **kwargs):
            if args.stop_after_steps is not None and state.global_step >= args.stop_after_steps:
                control.should_save = True
                control.should_training_stop = True
            return control

    trainer = Trainer(model=model, args=settings,
                      train_dataset=IndexedJsonlDataset(encoded_path),
                      data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
                      processing_class=tokenizer, callbacks=[StopAtStep()])
    if args.resume and not (args.resume / "trainer_state.json").is_file():
        ap.error("resume checkpoint has no trainer state")
    print(f"V10 TRAIN: {counts['encoded']} distinct edits, {steps} steps",
          flush=True)
    metrics = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None).metrics
    metrics["actual_global_step"] = trainer.state.global_step
    if args.stop_after_steps is not None and trainer.state.global_step != args.stop_after_steps:
        raise RuntimeError("training stopped at an unexpected global step")
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    (args.output / "train_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
