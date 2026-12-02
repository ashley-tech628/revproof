"""Train a copy-preserving multi-span edit-plan generator on v4 train data."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import ranked, sha256, write_json
from span_editor.train_updater_v4 import IndexedJsonlDataset, encode
from span_editor.v4_data import load
from span_editor.v6_plan import gold_plan, plan_prompt, serialize


def make_examples(rows, oof, tokenizer, encoded_path, max_edits, max_evidence,
                  max_input_length, max_target_length):
    counts = Counter()
    with encoded_path.open("wb") as stream:
        for n, row in enumerate(rows, 1):
            counts["selected_rows"] += 1
            counts["numeric_rows"] += bool(row["new_numbers"])
            row_encoded = False
            evidence_ids = list(dict.fromkeys(
                pair["evidence_id"] for pair in oof[row["id"]]["pairs"]
                if pair["sentence_index"] == row["edit_index"]))[:max_evidence]
            cited = next((i for i in evidence_ids if i in row["reference_ids"]), None)
            if cited is None:
                counts["skipped_missing_oof_reference"] += 1
            else:
                plan = gold_plan(row["old"], row["replacement"], cited)
                if not plan["edits"] or len(plan["edits"]) > max_edits:
                    counts["skipped_edit_count"] += 1
                else:
                    encoded = encode(tokenizer, plan_prompt(row, row["edit_index"], evidence_ids),
                                     serialize(plan), max_input_length, max_target_length)
                    if encoded is None:
                        counts["skipped_token_limit"] += 1
                    else:
                        stream.write((json.dumps(encoded, separators=(",", ":")) + "\n").encode())
                        counts["positive"] += 1
                        row_encoded = True
                        counts["one_edit"] += len(plan["edits"]) == 1
                        counts["multi_edit"] += len(plan["edits"]) > 1
                        counts["with_distractor"] += len(evidence_ids) > 1
            counts["encoded_rows"] += row_encoded
            counts["numeric_encoded_rows"] += row_encoded and bool(row["new_numbers"])
            if n == 1 or n % 1000 == 0 or n == len(rows):
                print(f"ENCODE V6: {n}/{len(rows)}, {dict(counts)}", flush=True)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--selector-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="google/flan-t5-xl")
    parser.add_argument("--max-train-rows", type=int, default=12000)
    parser.add_argument("--max-edits", type=int, default=12)
    parser.add_argument("--max-evidence", type=int, default=3)
    parser.add_argument("--max-input-length", type=int, default=1024)
    parser.add_argument("--max-target-length", type=int, default=384)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--scratch-dir", type=Path,
                        default=Path("/tmp/revproof_v6_editor"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if min(args.max_train_rows, args.max_edits, args.max_evidence, args.max_input_length,
           args.max_target_length, args.max_steps, args.save_steps,
           args.logging_steps) < 1:
        parser.error("limits must be positive")
    rows = ranked(load(args.train, "train"))[:args.max_train_rows]
    dev = load(args.dev, "dev")
    if {row["id"] for row in rows} & {row["id"] for row in dev}:
        parser.error("train/dev overlap")
    selector_file = args.selector_run / "protocol.json"
    oof_file = args.selector_run / "oof_predictions.jsonl"
    if not selector_file.is_file() or not oof_file.is_file():
        parser.error("missing cross-fitted selector")
    selector_protocol = json.loads(selector_file.read_text(encoding="utf-8"))
    if (selector_protocol.get("role") != "crossfit_sentence_evidence_selector_v4" or
            selector_protocol["train_sha256"] != sha256(args.train) or
            selector_protocol["dev_sha256"] != sha256(args.dev) or
            selector_protocol["selected_train_ids"][:len(rows)] != [r["id"] for r in rows]):
        parser.error("selector/data protocol mismatch")
    oof = {record["id"]: record for record in
           (json.loads(line) for line in oof_file.open(encoding="utf-8"))}
    if not {r["id"] for r in rows}.issubset(oof):
        parser.error("missing OOF training rows")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    encoded_path = args.scratch_dir / "encoded_train.jsonl"
    counts = make_examples(rows, oof, tokenizer, encoded_path, args.max_edits,
                           args.max_evidence,
                           args.max_input_length, args.max_target_length)
    if args.prepare_only:
        report = {"role": "v6_train_encoding_preflight",
                  "selected_train_rows": len(rows), "counts": counts,
                  "encoded_path": str(encoded_path)}
        write_json(args.output / "encoding_preflight.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return
    if counts.get("positive", 0) < 100:
        raise ValueError(f"too few encoded plans: {counts}")
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForSeq2SeqLM, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer,
                              TrainingArguments, set_seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    set_seed(args.seed)
    protocol = {"role": "crossfit_multi_span_sentence_editor_v6",
                "train_sha256": sha256(args.train), "dev_sha256": sha256(args.dev),
                "selector_protocol_sha256": sha256(selector_file),
                "oof_sha256": sha256(oof_file),
                "plan_code_sha256": sha256(Path(__file__).with_name("v6_plan.py")),
                "model": args.model, "selected_train_ids": [r["id"] for r in rows],
                "max_edits": args.max_edits, "max_evidence": args.max_evidence,
                "max_input_length": args.max_input_length,
                "max_target_length": args.max_target_length,
                "max_steps": args.max_steps, "seed": args.seed, "counts": counts,
                "warning": "Silver cited edits do not guarantee factual support."}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        parser.error("output has a different training protocol")
    write_json(protocol_file, protocol)
    examples = IndexedJsonlDataset(encoded_path)
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model, quantization_config=quant, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
        target_modules=["q", "v"], task_type="SEQ_2_SEQ_LM"))
    model.config.use_cache = False
    model.print_trainable_parameters()
    settings = TrainingArguments(
        output_dir=str(args.scratch_dir / "checkpoints"),
        max_steps=args.max_steps, per_device_train_batch_size=1,
        gradient_accumulation_steps=4, learning_rate=7e-5,
        logging_steps=args.logging_steps, save_strategy="steps",
        save_steps=min(args.save_steps, args.max_steps), save_total_limit=1,
        report_to="none", remove_unused_columns=False, seed=args.seed,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit")
    trainer = Trainer(model=model, args=settings, train_dataset=examples,
                      data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
                      processing_class=tokenizer)
    print(f"TRAIN V6: {len(examples)} plans, {args.max_steps} steps", flush=True)
    if args.resume and not (args.resume / "trainer_state.json").is_file():
        parser.error("resume checkpoint lacks trainer_state.json")
    metrics = trainer.train(resume_from_checkpoint=str(args.resume)
                            if args.resume else None).metrics
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    write_json(args.output / "train_metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
