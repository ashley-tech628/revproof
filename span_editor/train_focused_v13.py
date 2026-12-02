"""QLoRA-train Qwen14 on one evidence-conditioned edit at a time."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.focused_v13 import answer, focused_messages, training_cases
from span_editor.train_updater_v4 import IndexedJsonlDataset
from span_editor.train_v10 import select_rows
from span_editor.v2_data import load as load_v2
from span_editor.v4_data import load as load_v4


MODEL = "Qwen/Qwen3-14B"


def encode_case(tokenizer, row, view, phrase, max_input, max_target):
    messages = focused_messages(row, view)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False,
                           truncation=False).input_ids
    target_ids = tokenizer(answer(phrase), add_special_tokens=False,
                           truncation=False).input_ids + [tokenizer.eos_token_id]
    if len(prompt_ids) > max_input or len(target_ids) > max_target:
        return None
    return {"input_ids": prompt_ids + target_ids,
            "attention_mask": [1] * (len(prompt_ids) + len(target_ids)),
            "labels": [-100] * len(prompt_ids) + target_ids}


def load_crossfit(v4_train, oof_path):
    protocol_file = oof_path.parent / "protocol.json"
    if not protocol_file.is_file():
        raise ValueError("cross-fitted selector protocol missing")
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    if (protocol.get("role") != "crossfit_sentence_evidence_selector_v4" or
            protocol.get("train_sha256") != sha256(v4_train)):
        raise ValueError("OOF selector training data or role differs")
    v4 = {row["id"]: row for row in load_v4(v4_train, "train")}
    oof = {}
    for line in oof_path.open(encoding="utf-8"):
        record = json.loads(line)
        if record["id"] in oof or record["id"] not in v4:
            raise ValueError("duplicate or unknown OOF article")
        oof[record["id"]] = record["pairs"]
    if not oof:
        raise ValueError("empty OOF predictions")
    return v4, oof


def matching_pairs(row, v4, oof):
    older = v4.get(row["id"])
    if (older is None or older["source_sentences"] != row["source_sentences"] or
            older["evidence_items"] != row["evidence_items"]):
        return ()
    return [pair for pair in oof.get(row["id"], ())
            if (type(pair.get("sentence_index")) is int and
                type(pair.get("evidence_id")) is int and
                0 <= pair["sentence_index"] < len(row["source_sentences"]) and
                0 <= pair["evidence_id"] < len(row["evidence_items"]) and
                row["evidence_items"][pair["evidence_id"]])]


def prepare(args, tokenizer, destination):
    v2 = load_v2(args.v2_train, "train")[:args.max_v2_rows]
    v2_ids = {row["id"] for row in v2}
    v10 = [row for row in select_rows(args.v10_train, args.max_v10_edits)
           if row["id"] not in v2_ids]
    selected_ids = v2_ids | {row["id"] for row in v10}
    dev_ids = {row["id"] for row in load_v2(args.v2_dev, "dev")}
    with args.v10_dev.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                dev = json.loads(line)
                if dev.get("split") != "dev":
                    raise ValueError("v10 dev contains a non-development row")
                dev_ids.add(dev["id"])
    if selected_ids & dev_ids:
        raise ValueError("training IDs overlap a development split")
    v4, oof = load_crossfit(args.v4_train, args.oof)
    counts = Counter()
    keys = hashlib.sha256()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as output:
        total = len(v2) + len(v10)
        for index, (kind, row) in enumerate(
                [("v2", row) for row in v2] + [("v10", row) for row in v10], 1):
            counts["selected_" + kind] += 1
            keys.update(f"{kind}:{row['id']}:{row.get('sentence_index', row.get('edit_index'))}\n".encode())
            pairs = matching_pairs(row, v4, oof)
            counts["rows_with_matching_oof"] += bool(pairs)
            for view, phrase, label in training_cases(
                    row, kind, pairs, args.max_span_chars):
                encoded = encode_case(tokenizer, row, view, phrase,
                                      args.max_input_tokens, args.max_target_tokens)
                if encoded is None:
                    counts["over_token_limit"] += 1
                    continue
                output.write((json.dumps(encoded, separators=(",", ":")) + "\n").encode())
                counts["encoded"] += 1
                counts[label] += 1
            if index == 1 or index % 1000 == 0 or index == total:
                print(f"FOCUSED V13 PREPARE {index}/{total} {dict(counts)}", flush=True)
    return dict(counts), keys.hexdigest()


def collator(pad_id):
    import torch

    def pad(features):
        width = max(len(item["input_ids"]) for item in features)
        return {"input_ids": torch.tensor([
                    item["input_ids"] + [pad_id] * (width - len(item["input_ids"]))
                    for item in features]),
                "attention_mask": torch.tensor([
                    item["attention_mask"] + [0] * (width - len(item["attention_mask"]))
                    for item in features]),
                "labels": torch.tensor([
                    item["labels"] + [-100] * (width - len(item["labels"]))
                    for item in features])}
    return pad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-train", type=Path, required=True)
    parser.add_argument("--v2-dev", type=Path, required=True)
    parser.add_argument("--v10-train", type=Path, required=True)
    parser.add_argument("--v10-dev", type=Path, required=True)
    parser.add_argument("--v4-train", type=Path, required=True)
    parser.add_argument("--oof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, default=Path("/tmp/revproof_v13"))
    parser.add_argument("--max-v2-rows", type=int, default=10000)
    parser.add_argument("--max-v10-edits", type=int, default=20000)
    parser.add_argument("--max-input-tokens", type=int, default=768)
    parser.add_argument("--max-target-tokens", type=int, default=96)
    parser.add_argument("--max-span-chars", type=int, default=160)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--stop-after-steps", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--logging-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.stop_after_steps is None:
        args.stop_after_steps = args.max_steps
    if min(args.max_v2_rows, args.max_v10_edits, args.max_input_tokens,
           args.max_target_tokens, args.max_span_chars, args.max_steps,
           args.logging_steps) < 1:
        parser.error("all numeric limits must be positive")
    if not 1 <= args.stop_after_steps <= args.max_steps:
        parser.error("stop-after-steps must be within the planned schedule")
    scratch_state = args.scratch_dir / args.output.name / "trainer_state"
    if args.resume and (not args.resume.resolve().is_relative_to(scratch_state.resolve())
                        or not (args.resume / "trainer_state.json").is_file()
                        or not (args.resume / "optimizer.pt").is_file()):
        parser.error("resume must be a complete checkpoint in this run's scratch directory")
    if not all(path.is_file() for path in
               (args.v2_train, args.v2_dev, args.v10_train, args.v10_dev,
                args.v4_train, args.oof)):
        parser.error("missing converted training data or OOF predictions")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded_path = args.scratch_dir / args.output.name / "encoded_train.jsonl"
    counts, keys_hash = prepare(args, tokenizer, encoded_path)
    protocol = {"role": "crossfit_conditioned_single_candidate_qwen14_v13",
                "model": MODEL, "v2_train_sha256": sha256(args.v2_train),
                "v2_dev_sha256": sha256(args.v2_dev),
                "v10_train_sha256": sha256(args.v10_train),
                "v10_dev_sha256": sha256(args.v10_dev),
                "v4_train_sha256": sha256(args.v4_train),
                "oof_sha256": sha256(args.oof), "selected_keys_sha256": keys_hash,
                "code_sha256": sha256(Path(__file__)),
                "focused_code_sha256": sha256(Path(__file__).with_name("focused_v13.py")),
                "max_input_tokens": args.max_input_tokens,
                "max_target_tokens": args.max_target_tokens,
                "max_span_chars": args.max_span_chars, "max_steps": args.max_steps,
                "seed": args.seed, "counts": counts,
                "warning": "Silver references are weak supervision; train and dev remain separate."}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    if (protocol_path.exists() and
            json.loads(protocol_path.read_text(encoding="utf-8")) != protocol):
        parser.error("output directory contains another protocol")
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)
    if args.prepare_only:
        return
    if counts.get("rows_with_matching_oof", 0) < 100:
        parser.error("cross-fitted evidence matched fewer than 100 training edits")
    if counts.get("encoded", 0) < args.max_steps * 4:
        parser.error("fewer encoded examples than effective optimizer samples")
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, BitsAndBytesConfig, Trainer,
                              TrainerCallback, TrainingArguments, set_seed)

    class StopAtStep(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= requested_stop:
                control.should_save = True
                control.should_training_stop = True
            return control

    requested_stop = args.stop_after_steps

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    set_seed(args.seed)
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quant, device_map="auto")
    model = get_peft_model(prepare_model_for_kbit_training(base), LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    model.config.use_cache = False
    model.print_trainable_parameters()
    settings = TrainingArguments(
        output_dir=str(scratch_state),
        max_steps=args.max_steps, per_device_train_batch_size=1,
        gradient_accumulation_steps=4, learning_rate=5e-5,
        logging_steps=args.logging_steps, save_strategy="steps",
        save_steps=args.max_steps, save_total_limit=1, report_to="none",
        remove_unused_columns=False, seed=args.seed, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit", max_grad_norm=0.3)
    trainer = Trainer(model=model, args=settings,
                      train_dataset=IndexedJsonlDataset(encoded_path),
                      data_collator=collator(tokenizer.pad_token_id),
                      processing_class=tokenizer,
                      callbacks=[StopAtStep()])
    print(f"FOCUSED V13 TRAIN: {counts['encoded']} examples; "
          f"{args.max_steps} optimizer steps", flush=True)
    metrics = trainer.train(resume_from_checkpoint=str(args.resume)
                            if args.resume else None).metrics
    metrics["actual_global_step"] = trainer.state.global_step
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    (args.output / "train_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
