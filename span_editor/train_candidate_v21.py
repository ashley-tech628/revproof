"""QLoRA generator trained on gold and real locator-proposed training windows."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from span_editor.common import sha256
from span_editor.candidate_v21 import training_cases
from span_editor.train_locator_v16 import select_training
from span_editor.v2_data import load as load_v2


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


def encode(tokenizer, messages, answer, max_input, max_target):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    left = tokenizer(prompt, add_special_tokens=False).input_ids
    right = tokenizer(answer, add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
    if len(left) > max_input or len(right) > max_target:
        return None
    return {"input_ids": left + right,
            "attention_mask": [1] * (len(left) + len(right)),
            "labels": [-100] * len(left) + right}


def prepare(args, tokenizer):
    edits = select_training(args.v2_train, args.v10_train,
                            args.max_v2_rows, args.max_v10_edits)
    train_ids = {x["id"] for x in edits}
    dev_ids = {x["id"] for x in load_v2(args.v2_dev, "dev")}
    for line in args.v10_dev.open(encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            if row.get("split") != "dev":
                raise ValueError("V10 development file has a training row")
            dev_ids.add(row["id"])
    if train_ids & dev_ids:
        raise ValueError("training and development article IDs overlap")
    examples, counts = [], Counter()
    keys = hashlib.sha256()
    with args.train_proposals.open(encoding="utf-8") as stream:
        proposal_rows = [json.loads(line) for line in stream if line.strip()]
    if len(proposal_rows) != len(edits):
        raise ValueError("train proposal count differs from selected edits")
    for position, (edit, proposal_row) in enumerate(zip(edits, proposal_rows), 1):
        if (proposal_row["id"] != edit["id"] or
                proposal_row["edit_index"] != edit.get("edit_index", edit.get("sentence_index"))):
            raise ValueError(f"train proposal order/key mismatch at {position}")
        keys.update(f"{edit['id']}:{edit.get('edit_index', edit.get('sentence_index'))}\n".encode())
        cases = training_cases(edit, proposal_row["candidates"],
                               max_proposals=args.max_proposals)
        if not cases:
            counts["unusable_or_unsupported"] += 1
        for messages, answer, kind in cases:
            item = encode(tokenizer, messages, answer,
                          args.max_input_tokens, args.max_target_tokens)
            if item is None:
                counts["over_token_limit"] += 1
            else:
                examples.append(item)
                counts[kind] += 1
        if position == 1 or position % 250 == 0 or position == len(edits):
            print(f"V21 PREPARE {position}/{len(edits)} {dict(counts)}", flush=True)
    return examples, dict(counts), keys.hexdigest(), len(edits)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("v2_train", "v2_dev", "v10_train", "v10_dev", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--train-proposals", type=Path, required=True)
    ap.add_argument("--max-v2-rows", type=int, default=500)
    ap.add_argument("--max-v10-edits", type=int, default=1000)
    ap.add_argument("--max-input-tokens", type=int, default=512)
    ap.add_argument("--max-target-tokens", type=int, default=64)
    ap.add_argument("--max-proposals", type=int, default=3,
                    help="Additional distinct reconstructable locator windows per edit")
    ap.add_argument("--logging-steps", type=int, default=20)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--resume-auto", action="store_true",
                    help="Resume from the latest complete Trainer checkpoint")
    ap.add_argument("--max-planned-steps", type=int,
                    help="Abort before loading the model if one pass exceeds this step budget")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if min(args.max_v2_rows, args.max_v10_edits, args.max_input_tokens,
           args.max_target_tokens, args.max_proposals, args.logging_steps,
           args.save_steps) < 1:
        ap.error("limits must be positive")
    if args.max_planned_steps is not None and args.max_planned_steps < 1:
        ap.error("max-planned-steps must be positive")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    examples, counts, keys_hash, selected_edits = prepare(args, tokenizer)
    if counts.get("gold_positive", 0) < 100:
        ap.error("fewer than 100 supported positive edits")
    if counts.get("proposal_positive", 0) < 100:
        ap.error("fewer than 100 distinct reconstructable locator proposals; inspect the proposal model")
    effective_batch = 4
    steps = math.ceil(len(examples) / effective_batch)
    if args.max_planned_steps is not None and steps > args.max_planned_steps:
        ap.error(f"one pass needs {steps} steps, above --max-planned-steps={args.max_planned_steps}")
    protocol = {"role": "candidate_conditioned_generator_v21_pilot",
                "model": args.model, "selected_edits": selected_edits,
                "selected_keys_sha256": keys_hash,
                "v2_train_sha256": sha256(args.v2_train),
                "v2_dev_sha256": sha256(args.v2_dev),
                "v10_train_sha256": sha256(args.v10_train),
                "v10_dev_sha256": sha256(args.v10_dev),
                "code_sha256": sha256(Path(__file__)),
                "format_sha256": sha256(Path(__file__).with_name("focused_v17.py")),
                "prompt_sha256": sha256(Path(__file__).with_name("focused_v17.py")),
                "train_proposals_sha256": sha256(args.train_proposals),
                "max_proposals": args.max_proposals,
                "max_input_tokens": args.max_input_tokens,
                "max_target_tokens": args.max_target_tokens,
                "effective_batch_size": effective_batch,
                "steps": steps, "seed": args.seed, "counts": counts,
                "save_steps": args.save_steps,
                "warning": "Train-only locator proposals and silver targets; exactness does not prove factual support."}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        ap.error("output directory contains a different protocol")
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)
    if args.prepare_only:
        return
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, BitsAndBytesConfig,
                              Trainer, TrainingArguments, set_seed)
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for QLoRA training")
    set_seed(args.seed)
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    base = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=quant, device_map={"": 0},
        attn_implementation="sdpa")
    base.config.use_cache = False
    model = get_peft_model(prepare_model_for_kbit_training(base), LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    settings = TrainingArguments(
        output_dir=str(args.output / "trainer_state"), max_steps=steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=effective_batch,
        learning_rate=5e-5, warmup_ratio=0.03, lr_scheduler_type="linear",
        logging_steps=args.logging_steps, save_strategy="steps",
        save_steps=args.save_steps, save_total_limit=2, report_to="none",
        remove_unused_columns=False, seed=args.seed, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit", max_grad_norm=0.3,
        dataloader_num_workers=0)
    trainer = Trainer(model=model, args=settings, train_dataset=examples,
                      data_collator=collator(tokenizer.pad_token_id),
                      processing_class=tokenizer)
    print(f"V21 TRAIN {args.model}: {len(examples)} examples, {steps} steps, one pass", flush=True)
    checkpoints = sorted((args.output / "trainer_state").glob("checkpoint-*"),
                         key=lambda p: int(p.name.rsplit("-", 1)[-1]))
    complete = [p for p in checkpoints if
                not (p / "checkpoint-is-incomplete.txt").exists() and
                all((p / name).is_file() for name in
                    ("trainer_state.json", "optimizer.pt", "scheduler.pt")) and
                any((p / name).is_file() for name in
                    ("adapter_model.safetensors", "adapter_model.bin"))]
    resume = complete[-1] if args.resume_auto and complete else None
    if args.resume_auto and checkpoints and resume is None:
        ap.error("checkpoint directories exist, but none has complete trainer state")
    if resume:
        print(f"V21 RESUME from {resume}", flush=True)
    metrics = trainer.train(resume_from_checkpoint=str(resume) if resume else None).metrics
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    (args.output / "train_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
