"""Continue V2's infiller on full-corpus, boundary-expanded FRUIT edits."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from span_editor.v2_augmentation import short_expanded_windows, editor_prompt
from span_editor.full_edits_v10 import sha256
from span_editor.train_updater_v4 import IndexedJsonlDataset, encode
from span_editor.train_v10 import select_rows
from span_editor.window_v11 import (broad_radius_for, choose_evidence,
                                    training_prompt, training_windows)


def adapter_weights(path):
    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        candidate = path / name
        if candidate.is_file():
            return candidate
    raise ValueError("warm adapter weights missing")


def prepare(rows, tokenizer, destination, max_input, max_target, max_window_chars):
    counts = Counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as output:
        for index, row in enumerate(rows, 1):
            counts["selected_edits"] += 1
            evidence_id = choose_evidence(row)
            if evidence_id is None:
                counts["no_single_cited_item_covers_numbers"] += 1
                continue
            windows = short_expanded_windows(row["old"], row["replacement"])
            if not windows:
                counts["no_edit"] += 1
                continue
            wrote = False
            for variant, (start, end, phrase) in enumerate(windows):
                if len(phrase) > max_window_chars or end - start > max_window_chars:
                    counts["long_window"] += 1
                    continue
                question = editor_prompt(row, row["sentence_index"], evidence_id, start, end)
                encoded = encode(tokenizer, question, phrase, max_input, max_target)
                if encoded is None:
                    counts["over_token_limit"] += 1
                    continue
                copies = 3 if row["numeric"] else 1
                for _ in range(copies):
                    output.write((json.dumps(encoded, separators=(",", ":")) + "\n").encode())
                counts["encoded_windows"] += copies
                counts["numeric_oversampled_copies"] += copies - 1
                counts["expanded_windows" if variant else "minimal_windows"] += 1
                counts["numeric_windows"] += bool(row["numeric"])
                wrote = True
            counts["usable_distinct_edits"] += wrote
            if index == 1 or index % 1000 == 0 or index == len(rows):
                print(f"V12 PREPARE {index}/{len(rows)} {dict(counts)}", flush=True)
    return dict(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--warm-adapter", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-train-edits", type=int, default=50000)
    ap.add_argument("--max-input-length", type=int, default=1024)
    ap.add_argument("--max-target-length", type=int, default=192)
    ap.add_argument("--max-window-chars", type=int, default=240)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--stop-after-steps", type=int)
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--logging-steps", type=int, default=50)
    ap.add_argument("--scratch-dir", type=Path, default=Path("/tmp/revproof_v12"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--resume", type=Path)
    args = ap.parse_args()
    if (min(args.max_train_edits, args.max_input_length, args.max_target_length,
            args.max_window_chars, args.save_steps, args.logging_steps) < 1 or
            args.epochs <= 0 or args.max_steps is not None and args.max_steps < 1):
        ap.error("invalid numeric training limit")
    if not args.train.is_file() or not args.dev.is_file():
        ap.error("missing full-corpus V10 data")
    warm_protocol_path = args.warm_adapter.parent / "protocol.json"
    if not warm_protocol_path.is_file() or not (args.warm_adapter / "adapter_config.json").is_file():
        ap.error("missing V2 warm adapter or protocol")
    warm_protocol = json.loads(warm_protocol_path.read_text(encoding="utf-8"))
    if warm_protocol.get("role") != "reference_conditioned_span_infiller_v2":
        ap.error("warm adapter is not a V2 span infiller")
    weights = adapter_weights(args.warm_adapter)
    rows = select_rows(args.train, args.max_train_edits)
    selected_ids = {row["id"] for row in rows}
    with args.dev.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("split") != "dev" or row["id"] in selected_ids:
                ap.error("development split invalid or overlapping")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(warm_protocol["model"])
    encoded_path = args.scratch_dir / args.output.name / "encoded_train.jsonl"
    counts = prepare(rows, tokenizer, encoded_path, args.max_input_length,
                     args.max_target_length, args.max_window_chars)
    steps = args.max_steps or math.ceil(args.epochs * counts.get("encoded_windows", 0) / 4)
    if args.stop_after_steps is not None and not 1 <= args.stop_after_steps <= steps:
        ap.error("stop-after-steps must be inside planned training")
    protocol = {"role": "warm_v2_small_window_fields_v12",
                "model": warm_protocol["model"], "train_sha256": sha256(args.train),
                "dev_sha256": sha256(args.dev),
                "warm_protocol_sha256": sha256(warm_protocol_path),
                "warm_weights_sha256": sha256(weights),
                "selected_edits": len(rows),
                "selected_keys_sha256": hashlib.sha256(
                    ",".join(f"{r['id']}:{r['sentence_index']}" for r in rows).encode()
                    ).hexdigest(),
                "max_input_length": args.max_input_length,
                "max_target_length": args.max_target_length,
                "max_window_chars": args.max_window_chars,
                "effective_batch_size": 4, "max_steps": steps,
                "planned_epochs": args.epochs, "seed": args.seed,
                "counts": counts,
                "warning": "Silver references and exact match are not factual support."}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / "protocol.json"
    if protocol_file.is_file() and json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        ap.error("output contains a different V11 experiment")
    protocol_file.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)
    if args.prepare_only:
        return
    if counts.get("encoded_windows", 0) < 100:
        ap.error("too few encoded windows")
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import (AutoModelForSeq2SeqLM, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainerCallback,
                              TrainingArguments, set_seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    set_seed(args.seed)
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    base = AutoModelForSeq2SeqLM.from_pretrained(warm_protocol["model"],
                                                 quantization_config=quant,
                                                 device_map="auto")
    model = PeftModel.from_pretrained(
        prepare_model_for_kbit_training(base), str(args.warm_adapter), is_trainable=True)
    model.config.use_cache = False
    model.print_trainable_parameters()
    settings = TrainingArguments(
        output_dir=str(args.scratch_dir / args.output.name / "trainer_state"),
        max_steps=steps, per_device_train_batch_size=1,
        gradient_accumulation_steps=4, learning_rate=3e-5,
        logging_steps=args.logging_steps, save_strategy="steps",
        save_steps=args.save_steps, save_total_limit=2, report_to="none",
        remove_unused_columns=False, seed=args.seed, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit")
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
        ap.error("resume checkpoint lacks trainer state")
    metrics = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None).metrics
    metrics["actual_global_step"] = trainer.state.global_step
    if args.stop_after_steps is not None and trainer.state.global_step != args.stop_after_steps:
        raise RuntimeError("V12 stopped at an unexpected step")
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    (args.output / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
