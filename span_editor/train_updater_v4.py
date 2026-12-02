"""Train FLAN-T5-XL to KEEP or rewrite one evidence-grounded sentence.

Training uses gold-labelled positives plus genuinely out-of-fold selector
proposals. Wrong sentence/evidence proposals teach the model to abstain.
"""

import argparse
import gc
import json
from pathlib import Path
import re

from span_editor.common import ranked, sha256, write_json
from span_editor.v4_data import load
from span_editor.v4_plan import edit_prompt, prompt, target


_CAPITALIZED = re.compile(r"\b[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'’.-]+\b")


class IndexedJsonlDataset:
    """Keep tokenized examples on disk instead of retaining every Python list."""

    def __init__(self, path):
        self.path = Path(path)
        self.offsets = []
        with self.path.open("rb") as stream:
            while True:
                position = stream.tell()
                if not stream.readline():
                    break
                self.offsets.append(position)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            return json.loads(stream.readline())


def training_choices(row, proposals, max_negatives=2, max_positives=2):
    ranked_refs = [p["evidence_id"] for p in proposals
                   if p["sentence_index"] == row["edit_index"] and
                   p["evidence_id"] in row["reference_ids"]]
    refs = list(dict.fromkeys(ranked_refs + row["reference_ids"]))
    positives = [(row["edit_index"], i) for i in refs[:max_positives]]
    if max_negatives == 0:
        return positives
    negatives = []
    for pair in proposals:
        key = (pair["sentence_index"], pair["evidence_id"])
        if key in positives or key in negatives:
            continue
        if key[0] == row["edit_index"] and key[1] in row["reference_ids"]:
            continue
        # An unlabelled evidence item can still support the silver edit. Avoid
        # treating a same-sentence item containing every novel number as a
        # hard negative merely because the heuristic reference omitted it.
        if key[0] == row["edit_index"]:
            evidence = row["evidence_items"][key[1]]
            novel_names = ({x.casefold() for x in _CAPITALIZED.findall(row["replacement"])} -
                           {x.casefold() for x in _CAPITALIZED.findall(row["old"])})
            apparent_support = bool(row["new_numbers"] or novel_names) and all(
                number in evidence for number in row["new_numbers"]) and all(
                name in evidence.casefold() for name in novel_names)
            if apparent_support:
                continue
        negatives.append(key)
        if len(negatives) >= max_negatives:
            break
    return positives + negatives


def encode(tokenizer, text, answer, max_input, max_target):
    inputs = tokenizer(text, add_special_tokens=True, truncation=False).input_ids
    labels = tokenizer(answer, add_special_tokens=True, truncation=False).input_ids
    if len(inputs) > max_input or len(labels) > max_target:
        return None
    return {"input_ids": inputs, "attention_mask": [1] * len(inputs),
            "labels": labels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--selector-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="google/flan-t5-xl")
    parser.add_argument("--max-train-rows", type=int, default=50000)
    parser.add_argument("--max-input-length", type=int, default=1024)
    parser.add_argument("--max-target-length", type=int, default=256)
    parser.add_argument("--max-negatives", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=18000)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--logging-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--edit-only", action="store_true")
    parser.add_argument("--scratch-dir", type=Path,
                        default=Path("/tmp/revproof_updater_v4"))
    args = parser.parse_args()
    if min(args.max_train_rows, args.max_input_length, args.max_target_length,
           args.max_steps, args.save_steps, args.logging_steps) < 1 or args.max_negatives < 0:
        parser.error("invalid training limits")
    if args.edit_only and args.max_negatives != 0:
        parser.error("--edit-only requires --max-negatives 0")
    train = ranked(load(args.train, "train"))[:args.max_train_rows]
    dev = load(args.dev, "dev")
    if {r["id"] for r in train} & {r["id"] for r in dev}:
        parser.error("training/development ID overlap")
    selector_protocol_file = args.selector_run / "protocol.json"
    oof_file = args.selector_run / "oof_predictions.jsonl"
    if not selector_protocol_file.is_file() or not oof_file.is_file():
        parser.error("missing cross-fitted selector output")
    selector_protocol = json.loads(selector_protocol_file.read_text(encoding="utf-8"))
    train_ids = [r["id"] for r in train]
    if (selector_protocol.get("role") != "crossfit_sentence_evidence_selector_v4" or
            selector_protocol["train_sha256"] != sha256(args.train) or
            selector_protocol["dev_sha256"] != sha256(args.dev) or
            selector_protocol["selected_train_ids"][:len(train_ids)] != train_ids):
        parser.error("selector/data protocol mismatch")
    oof = {}
    with oof_file.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["id"] in oof:
                parser.error("duplicate OOF ID")
            oof[record["id"]] = record
    if not set(train_ids).issubset(oof):
        parser.error("missing OOF training row")

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainingArguments,
                              set_seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    encoded_path = args.scratch_dir / args.output.name / "encoded_train.jsonl"
    encoded_path.parent.mkdir(parents=True, exist_ok=True)
    positive = negative = skipped = 0
    with encoded_path.open("wb") as encoded:
        for n, row in enumerate(train, 1):
            choices = training_choices(row, oof[row["id"]]["pairs"], args.max_negatives)
            for sentence_id, evidence_id in choices:
                answer = target(row, sentence_id, evidence_id)
                text = (edit_prompt(row, sentence_id, evidence_id) if args.edit_only
                        else prompt(row, sentence_id, evidence_id))
                item = encode(tokenizer, text,
                              answer, args.max_input_length, args.max_target_length)
                if item is None:
                    skipped += 1
                    continue
                encoded.write((json.dumps(item, separators=(",", ":")) + "\n").encode())
                positive += answer.startswith("EDIT:")
                negative += answer == "KEEP"
            if n == 1 or n % 1000 == 0 or n == len(train):
                print(f"ENCODE UPDATER V4: {n}/{len(train)}, positive={positive}, "
                      f"negative={negative}, skipped={skipped}", flush=True)
    if positive < 100 or (not args.edit_only and negative < 100):
        raise ValueError("too few valid training examples")
    examples = IndexedJsonlDataset(encoded_path)
    if len(examples) != positive + negative:
        raise ValueError("encoded example count mismatch")
    protocol = {"role": "crossfit_evidence_sentence_updater_v4",
                "model": args.model, "train_sha256": sha256(args.train),
                "dev_sha256": sha256(args.dev),
                "selector_protocol_sha256": sha256(selector_protocol_file),
                "oof_sha256": sha256(oof_file), "selected_train_ids": train_ids,
                "positive": positive, "negative": negative, "skipped": skipped,
                "max_input_length": args.max_input_length,
                "max_target_length": args.max_target_length,
                "max_negatives": args.max_negatives,
                "max_steps": args.max_steps, "seed": args.seed}
    if args.edit_only:
        protocol["mode"] = "edit_only_v1"
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        parser.error("updater output has a different protocol")
    write_json(path, protocol)
    del train, dev, oof
    gc.collect()
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model,
                                                  quantization_config=quant,
                                                  device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
        target_modules=["q", "v"], task_type="SEQ_2_SEQ_LM"))
    model.config.use_cache = False
    model.print_trainable_parameters()
    settings = TrainingArguments(
        output_dir=str(args.output / "checkpoints"), max_steps=args.max_steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=7e-5, logging_steps=args.logging_steps,
        save_strategy="steps", save_steps=min(args.save_steps, args.max_steps),
        save_total_limit=2, report_to="none", remove_unused_columns=False,
        seed=args.seed, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit")
    trainer = Trainer(model=model, args=settings, train_dataset=examples,
                      data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
                      processing_class=tokenizer)
    print(f"START UPDATER V4: {args.max_steps} steps", flush=True)
    metrics = trainer.train(resume_from_checkpoint=str(args.resume)
                            if args.resume else None).metrics
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    write_json(args.output / "train_metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
