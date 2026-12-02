"""Train T5 to fill predicted source masks from one selected evidence item."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256, write_json
from span_editor.train_updater_v4 import IndexedJsonlDataset, encode
from span_editor.v7_data import (cited_oof_pair, gold_spans, training_rows,
                                 wrong_oof_evidence)
from span_editor.v7_mask import infill_prompt, infill_target


def make_examples(rows, oof, span_tokenizer, tokenizer, encoded_path,
                  max_spans, max_input_length, max_target_length,
                  negative_every=4):
    counts = Counter()
    with encoded_path.open("wb") as stream:
        for n, row in enumerate(rows, 1):
            counts["rows"] += 1
            counts["numeric_rows"] += bool(row["new_numbers"])
            cited = cited_oof_pair(row, oof[row["id"]])
            if cited is None:
                counts["missing_cited_oof_pair"] += 1
                continue
            try:
                spans = gold_spans(row, span_tokenizer, max_spans)
            except ValueError:
                counts["unrepresentable"] += 1
                continue
            boundaries = [(a, b) for a, b, _ in spans]
            replacement = [value for _, _, value in spans]
            evidence = row["evidence_items"][cited["evidence_id"]]
            prompt = infill_prompt(row["old"], evidence, boundaries)
            positive = encode(tokenizer, prompt, infill_target(replacement),
                              max_input_length, max_target_length)
            if positive is None:
                counts["token_limit"] += 1
                continue
            stream.write((json.dumps(positive, separators=(",", ":")) + "\n").encode())
            counts["positive"] += 1
            counts["numeric_positive"] += bool(row["new_numbers"])
            counts[f"spans_{len(spans)}"] += 1
            if negative_every and counts["positive"] % negative_every == 0:
                wrong_id = wrong_oof_evidence(row, oof[row["id"]])
                if wrong_id is not None:
                    wrong_prompt = infill_prompt(
                        row["old"], row["evidence_items"][wrong_id], boundaries)
                    unchanged = [row["old"][a:b] for a, b in boundaries]
                    negative = encode(tokenizer, wrong_prompt,
                                      infill_target(unchanged),
                                      max_input_length, max_target_length)
                    if negative is not None:
                        stream.write((json.dumps(negative, separators=(",", ":")) + "\n").encode())
                        counts["negative_distractor"] += 1
            if n == 1 or n % 1000 == 0 or n == len(rows):
                print(f"ENCODE INFILLER V7: {n}/{len(rows)} {dict(counts)}", flush=True)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--selector-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="google/flan-t5-xl")
    parser.add_argument("--span-model", default="FacebookAI/roberta-base")
    parser.add_argument("--max-train-rows", type=int, default=12000)
    parser.add_argument("--max-spans", type=int, default=8)
    parser.add_argument("--max-input-length", type=int, default=1024)
    parser.add_argument("--max-target-length", type=int, default=192)
    parser.add_argument("--max-steps", type=int, default=750)
    parser.add_argument("--save-steps", type=int, default=250)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--negative-every", type=int, default=4)
    parser.add_argument("--scratch-dir", type=Path,
                        default=Path("/tmp/revproof_v7_infiller"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if min(args.max_train_rows, args.max_spans, args.max_input_length,
           args.max_target_length, args.max_steps, args.save_steps,
           args.logging_steps) < 1 or args.negative_every < 0:
        parser.error("invalid training limits")
    rows, oof, selector_protocol, oof_file = training_rows(
        args.train, args.dev, args.selector_run, args.max_train_rows)
    from transformers import AutoTokenizer
    span_tokenizer = AutoTokenizer.from_pretrained(args.span_model, use_fast=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.convert_tokens_to_ids("<extra_id_0>") == tokenizer.unk_token_id:
        parser.error("selected model lacks T5 sentinel tokens")
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    encoded_path = args.scratch_dir / "encoded_train.jsonl"
    counts = make_examples(rows, oof, span_tokenizer, tokenizer, encoded_path,
                           args.max_spans, args.max_input_length,
                           args.max_target_length, args.negative_every)
    protocol = {"role": "v7_multispan_evidence_infiller",
                "train_sha256": sha256(args.train), "dev_sha256": sha256(args.dev),
                "selector_protocol_sha256": sha256(selector_protocol),
                "oof_sha256": sha256(oof_file), "model": args.model,
                "mask_code_sha256": sha256(Path(__file__).with_name("v7_mask.py")),
                "span_model": args.span_model,
                "train_ids": [row["id"] for row in rows], "counts": counts,
                "max_spans": args.max_spans,
                "max_input_length": args.max_input_length,
                "max_target_length": args.max_target_length,
                "max_steps": args.max_steps, "negative_every": args.negative_every,
                "seed": args.seed,
                "warning": "Silver edits and mechanical distractors do not establish factual support."}
    if args.prepare_only:
        write_json(args.output / "preflight.json", protocol)
        print(json.dumps(counts, indent=2), flush=True)
        return
    if counts.get("positive", 0) < 100:
        raise ValueError("too few representable training edits")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        parser.error("output has a different training protocol")
    write_json(path, protocol)
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForSeq2SeqLM, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainingArguments,
                              set_seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    set_seed(args.seed)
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
    bf16 = torch.cuda.is_bf16_supported()
    settings = TrainingArguments(
        output_dir=str(args.scratch_dir / "checkpoints"), max_steps=args.max_steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=7e-5, logging_steps=args.logging_steps,
        save_strategy="steps", save_steps=min(args.save_steps, args.max_steps),
        save_total_limit=1, report_to="none", remove_unused_columns=False,
        seed=args.seed, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit")
    examples = IndexedJsonlDataset(encoded_path)
    trainer = Trainer(model=model, args=settings, train_dataset=examples,
                      data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
                      processing_class=tokenizer)
    if args.resume and not (args.resume / "trainer_state.json").is_file():
        parser.error("resume checkpoint lacks trainer_state.json")
    print(f"TRAIN INFILLER V7: {len(examples)} records, {args.max_steps} steps", flush=True)
    metrics = trainer.train(resume_from_checkpoint=str(args.resume)
                            if args.resume else None).metrics
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    write_json(args.output / "train_metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
