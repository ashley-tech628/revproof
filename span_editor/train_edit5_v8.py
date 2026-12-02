"""Train FLAN-T5-XL on full-article, official FRUIT EDIT5 pairs."""

import argparse
from collections import Counter
import hashlib
import heapq
import json
from pathlib import Path

from span_editor.common import write_json
from span_editor.edit5_v8 import NUMBER, parse_edit5, validate_training_row
from span_editor.train_updater_v4 import IndexedJsonlDataset, encode


def digest(path):
    hash_object = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hash_object.update(block)
    return hash_object.hexdigest()


def jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def request_stop_at_step(state, control, stop_after_steps):
    if stop_after_steps is not None and state.global_step >= stop_after_steps:
        control.should_save = True
        control.should_training_stop = True
    return control


def select_train(paths, limit):
    """Choose a stable ID-hash sample across all nine train shards."""
    heap, seen = [], set()
    counts = Counter()
    for path in paths:
        for row in jsonl(path):
            counts["total_train_rows"] += 1
            if row.get("split") != "train" or row.get("source_dataset") != "FRUIT-WIKI":
                raise ValueError(f"non-FRUIT training row in {path}")
            identity = int(row["id"])
            if identity in seen:
                raise ValueError(f"duplicate training ID: {identity}")
            seen.add(identity)
            score = int.from_bytes(hashlib.sha256(str(identity).encode()).digest(), "big")
            item = (-score, identity, row)
            if len(heap) < limit:
                heapq.heappush(heap, item)
            elif score < -heap[0][0]:
                heapq.heapreplace(heap, item)
    selected = [entry[2] for entry in sorted(heap, reverse=True)]
    counts["sampled_train_rows"] = len(selected)
    return selected, seen, dict(counts)


def prepare(rows, tokenizer, encoded_path, max_input, max_target):
    counts = Counter()
    encoded_path.parent.mkdir(parents=True, exist_ok=True)
    with encoded_path.open("wb") as stream:
        for number, row in enumerate(rows, 1):
            counts["selected"] += 1
            problem = validate_training_row(row)
            if problem:
                counts[problem] += 1
                continue
            sample = encode(tokenizer, row["input"], row["target"], max_input, max_target)
            if sample is None:
                counts["over_token_limit"] += 1
                continue
            stream.write((json.dumps(sample, separators=(",", ":")) + "\n").encode())
            counts["encoded"] += 1
            counts["numeric_edits"] += bool(
                Counter(NUMBER.findall(row["gold"])) -
                Counter(NUMBER.findall(row["source"])))
            _, audit = parse_edit5(row["input"], row["target"], check_numbers=False)
            counts["multi_edit"] += len(audit["edits"]) > 1
            if number == 1 or number % 1000 == 0 or number == len(rows):
                print(f"EDIT5 ENCODE: {number}/{len(rows)}, {dict(counts)}", flush=True)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="google/flan-t5-xl")
    parser.add_argument("--max-train-rows", type=int, default=50000)
    parser.add_argument("--max-input-length", type=int, default=1024)
    parser.add_argument("--max-target-length", type=int, default=384)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--stop-after-steps", type=int,
                        help="Save and exit at this global step while retaining the max-steps LR schedule")
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--scratch-dir", type=Path, default=Path("/tmp/revproof_edit5_v8"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if len(args.train) != 9 or any(not path.is_file() for path in [*args.train, args.dev]):
        parser.error("requires all nine converted FRUIT train shards and the dev shard")
    expected = {f"train_{i:05d}.jsonl" for i in range(9)}
    if {p.name for p in args.train} != expected or args.dev.name != "dev_00009.jsonl":
        parser.error("unexpected FRUIT shard filenames")
    if min(args.max_train_rows, args.max_input_length, args.max_target_length,
           args.max_steps, args.save_steps, args.logging_steps) < 1:
        parser.error("limits must be positive")
    if args.stop_after_steps is not None and not 1 <= args.stop_after_steps <= args.max_steps:
        parser.error("--stop-after-steps must be between 1 and --max-steps")

    rows, train_ids, population = select_train(args.train, args.max_train_rows)
    dev_ids = set()
    for row in jsonl(args.dev):
        if row.get("split") != "dev" or row.get("source_dataset") != "FRUIT-WIKI":
            parser.error("wrong development dataset or split")
        dev_ids.add(int(row["id"]))
    if train_ids & dev_ids:
        parser.error("train/development ID overlap")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    encoded_path = args.scratch_dir / "encoded_train.jsonl"
    counts = prepare(rows, tokenizer, encoded_path, args.max_input_length,
                     args.max_target_length)
    report = {"role": "fruit_full_article_edit5_v8", "population": population,
              "counts": counts, "max_input_length": args.max_input_length,
              "max_target_length": args.max_target_length,
              "train_files": {path.name: digest(path) for path in args.train},
              "dev_sha256": digest(args.dev), "model": args.model,
              "selected_ids_sha256": hashlib.sha256(
                  ",".join(str(row["id"]) for row in rows).encode()).hexdigest(),
              "max_steps": args.max_steps, "seed": args.seed,
              "code_sha256": digest(Path(__file__).with_name("edit5_v8.py")),
              "warning": "Silver references are not proof of factual support."}
    write_json(args.output / "preflight.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if args.prepare_only:
        return
    if counts.get("encoded", 0) < 1000:
        parser.error("too few eligible training rows; inspect preflight.json")

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForSeq2SeqLM, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainerCallback,
                              TrainingArguments, set_seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    set_seed(args.seed)
    protocol_file = args.output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text(encoding="utf-8")) != report:
        parser.error("output already contains a different training protocol")
    write_json(protocol_file, report)
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, quantization_config=quant,
                                                  device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
        target_modules=["q", "v"], task_type="SEQ_2_SEQ_LM"))
    model.config.use_cache = False
    model.print_trainable_parameters()
    settings = TrainingArguments(
        output_dir=str(args.scratch_dir / "checkpoints"), max_steps=args.max_steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=7e-5, logging_steps=args.logging_steps,
        save_strategy="steps", save_steps=min(args.save_steps, args.max_steps),
        save_total_limit=1, report_to="none", remove_unused_columns=False,
        seed=args.seed, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit")
    class StopAtStep(TrainerCallback):
        def on_step_end(self, arguments, state, control, **kwargs):
            return request_stop_at_step(state, control, args.stop_after_steps)

    trainer = Trainer(model=model, args=settings,
                      train_dataset=IndexedJsonlDataset(encoded_path),
                      data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
                      processing_class=tokenizer,
                      callbacks=[StopAtStep()])
    if args.resume and not (args.resume / "trainer_state.json").is_file():
        parser.error("resume checkpoint lacks trainer state")
    print(f"TRAIN EDIT5 V8: {counts['encoded']} examples, {args.max_steps} steps", flush=True)
    metrics = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None).metrics
    metrics["actual_global_step"] = trainer.state.global_step
    metrics["requested_stop_after_steps"] = args.stop_after_steps
    if args.stop_after_steps is not None and trainer.state.global_step != args.stop_after_steps:
        raise RuntimeError(f"expected step {args.stop_after_steps}, got {trainer.state.global_step}")
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    write_json(args.output / "train_metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
