"""Train a field-copy span infiller on V4 revisions and OOF evidence noise.

The output is KEEP or an EDIT phrase containing at most one {Vn} reference.
Preparation can run without a GPU; only `train` loads the quantized model.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from fruit_span import extract_span
from span_editor.common import ranked, sha256, write_json
from span_editor.train_updater_v4 import IndexedJsonlDataset, encode
from span_editor.v4_data import load
from span_editor.v9_plan import NUMBER, evidence_slots, gold_template, prompt


def positive_example(row, evidence_id, max_span_chars, max_slots):
    span, reason = extract_span(row, max_span_chars=max_span_chars,
                                min_retained=0.25)
    if span is None:
        return None, reason
    item = row["evidence_items"][evidence_id]
    slots = evidence_slots(item, max_slots=max_slots)
    answer, slot = gold_template(span["new_span"], span["old_span"], slots)
    novel_numbers = set(NUMBER.findall(span["new_span"])) - set(NUMBER.findall(span["old_span"]))
    if novel_numbers and (slot is None or not novel_numbers.issubset(
            set(NUMBER.findall(slot["value"])))):
        return None, "numeric_copy_unaligned"
    text = prompt(row["source_sentences"], span["edit_index"],
                  span["span_start"], span["span_end"], evidence_id, item, slots)
    return (text, answer, span, slot), None


def negative_evidence(row, oof_pairs, positive_id, new_span):
    """Pick a predicted distractor that does not literally contain the target."""
    for pair in oof_pairs:
        if pair["sentence_index"] != row["edit_index"]:
            continue
        evidence_id = pair["evidence_id"]
        if evidence_id == positive_id or evidence_id in row["reference_ids"]:
            continue
        item = row["evidence_items"][evidence_id]
        if new_span.casefold() in item.casefold():
            continue
        novel_numbers = set(NUMBER.findall(new_span)) - set(NUMBER.findall(row["old"]))
        if novel_numbers & set(NUMBER.findall(item)):
            continue
        return evidence_id
    return None


def prepare(rows, oof, tokenizer, encoded_path, max_input, max_target,
            max_span_chars, max_slots, with_negatives, copy_repeat=2,
            numeric_repeat=5, negative_every=4):
    counts = Counter()
    encoded_path.parent.mkdir(parents=True, exist_ok=True)
    with encoded_path.open("wb") as stream:
        for index, row in enumerate(rows, 1):
            counts["selected"] += 1
            proposals = oof[row["id"]]["pairs"]
            proposed_refs = [p["evidence_id"] for p in proposals
                             if p["sentence_index"] == row["edit_index"] and
                             p["evidence_id"] in row["reference_ids"]]
            references = list(dict.fromkeys(proposed_refs + row["reference_ids"]))
            if not references:
                counts["missing_reference"] += 1
                continue
            evidence_id = references[0]
            positive, reason = positive_example(row, evidence_id,
                                                max_span_chars, max_slots)
            if positive is None:
                counts[reason] += 1
                continue
            text, answer, span, slot = positive
            encoded = encode(tokenizer, text, answer, max_input, max_target)
            if encoded is None:
                counts["over_token_limit"] += 1
                continue
            novel_numeric = bool(set(NUMBER.findall(span["new_span"])) -
                                 set(NUMBER.findall(span["old_span"])))
            repetitions = (numeric_repeat if novel_numeric else
                           copy_repeat if slot is not None else 1)
            serialized = (json.dumps(encoded, separators=(",", ":")) + "\n").encode()
            for _ in range(repetitions):
                stream.write(serialized)
            counts["train_records"] += repetitions
            counts["positive"] += 1
            counts["copy_positive" if slot is not None else "literal_positive"] += 1
            counts["numeric_positive"] += novel_numeric
            counts["table_copy_positive"] += bool(slot and slot["row"] is not None)
            if with_negatives and counts["positive"] % negative_every == 0:
                distractor_id = negative_evidence(row, proposals, evidence_id,
                                                  span["new_span"])
                if distractor_id is not None:
                    item = row["evidence_items"][distractor_id]
                    negative_text = prompt(row["source_sentences"], span["edit_index"],
                                           span["span_start"], span["span_end"],
                                           distractor_id, item, evidence_slots(item, max_slots))
                    negative = encode(tokenizer, negative_text, "KEEP", max_input,
                                      max_target)
                    if negative is not None:
                        stream.write((json.dumps(negative, separators=(",", ":")) +
                                      "\n").encode())
                        counts["negative"] += 1
                        counts["train_records"] += 1
            if index == 1 or index % 1000 == 0 or index == len(rows):
                print(f"V9 PREPARE {index}/{len(rows)} {dict(counts)}", flush=True)
    return dict(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--selector-run", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--scratch-dir", type=Path, default=Path("/tmp/revproof_v9"))
    ap.add_argument("--model", default="google/flan-t5-xl")
    ap.add_argument("--max-train-rows", type=int, default=12000)
    ap.add_argument("--max-input-length", type=int, default=768)
    ap.add_argument("--max-target-length", type=int, default=96)
    ap.add_argument("--max-span-chars", type=int, default=100)
    ap.add_argument("--max-slots", type=int, default=24)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--logging-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-negatives", action="store_true")
    ap.add_argument("--copy-repeat", type=int, default=2)
    ap.add_argument("--numeric-repeat", type=int, default=5)
    ap.add_argument("--negative-every", type=int, default=4)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if min(args.max_train_rows, args.max_input_length, args.max_target_length,
           args.max_span_chars, args.max_slots, args.max_steps,
           args.logging_steps, args.copy_repeat, args.numeric_repeat,
           args.negative_every) < 1:
        ap.error("numeric limits must be positive")
    if not args.train.is_file() or not args.dev.is_file():
        ap.error("missing converted V4 train or dev file")
    selector_protocol = args.selector_run / "protocol.json"
    oof_file = args.selector_run / "oof_predictions.jsonl"
    if not selector_protocol.is_file() or not oof_file.is_file():
        ap.error("missing cross-fitted V4 selector protocol or OOF predictions")
    selector = json.loads(selector_protocol.read_text(encoding="utf-8"))
    rows = ranked(load(args.train, "train"))[:args.max_train_rows]
    dev = load(args.dev, "dev")
    ids = [r["id"] for r in rows]
    if ({r["id"] for r in dev} & set(ids) or
            selector.get("role") != "crossfit_sentence_evidence_selector_v4" or
            selector.get("train_sha256") != sha256(args.train) or
            selector.get("dev_sha256") != sha256(args.dev) or
            selector.get("selected_train_ids", [])[:len(ids)] != ids):
        ap.error("train/dev or OOF selector protocol mismatch")
    oof = {}
    with oof_file.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["id"] in oof:
                ap.error("duplicate OOF ID")
            oof[record["id"]] = record
    if not set(ids).issubset(oof):
        ap.error("missing OOF predictions for selected rows")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    encoded_path = args.scratch_dir / args.output.name / "encoded.jsonl"
    counts = prepare(rows, oof, tokenizer, encoded_path,
                     args.max_input_length, args.max_target_length,
                     args.max_span_chars, args.max_slots, not args.no_negatives,
                     args.copy_repeat, args.numeric_repeat, args.negative_every)
    protocol = {"role": "field_copy_span_infiller_v9", "model": args.model,
                "train_sha256": sha256(args.train), "dev_sha256": sha256(args.dev),
                "selector_protocol_sha256": sha256(selector_protocol),
                "oof_sha256": sha256(oof_file), "selected_ids_sha256":
                hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest(),
                "max_train_rows": len(rows), "max_input_length": args.max_input_length,
                "max_target_length": args.max_target_length,
                "max_span_chars": args.max_span_chars, "max_slots": args.max_slots,
                "max_steps": args.max_steps, "with_negatives": not args.no_negatives,
                "copy_repeat": args.copy_repeat,
                "numeric_repeat": args.numeric_repeat,
                "negative_every": args.negative_every,
                "seed": args.seed, "counts": counts,
                "warning": "Silver references do not certify factual support."}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        ap.error("output contains a different V9 training protocol")
    write_json(protocol_path, protocol)
    print(json.dumps(protocol, indent=2), flush=True)
    if args.prepare_only:
        return
    if counts.get("positive", 0) < 100 or counts.get("copy_positive", 0) < 30:
        ap.error("too few eligible V9 examples; inspect protocol.json")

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
        max_steps=args.max_steps, per_device_train_batch_size=1,
        gradient_accumulation_steps=4, learning_rate=7e-5,
        logging_steps=args.logging_steps, save_strategy="no", report_to="none",
        remove_unused_columns=False, seed=args.seed, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit")
    trainer = Trainer(model=model, args=settings,
                      train_dataset=IndexedJsonlDataset(encoded_path),
                      data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
                      processing_class=tokenizer)
    print(f"TRAIN V9: {args.max_steps} steps", flush=True)
    metrics = trainer.train().metrics
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    write_json(args.output / "train_metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
