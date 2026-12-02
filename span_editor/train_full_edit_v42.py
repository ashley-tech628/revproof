"""Train a Qwen3-14B QLoRA full-edit expert on official FRUIT train shards.

Shards 0-7 train the generator; shards 8-9 are reserved for real-candidate
fusion training and validation. The later-period gold_test is never opened.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from span_editor.full_edit_v42 import messages, read_tfrecord, require_train_shard
from span_editor.train_candidate_v21 import collator
from span_editor.train_sentence_v36 import complete_checkpoint
from span_editor.common import sha256


def encode(tokenizer, inputs, target, max_input, max_target):
    prompt = tokenizer.apply_chat_template(
        messages(inputs), tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    left = tokenizer(prompt, add_special_tokens=False).input_ids
    right = tokenizer(target.strip(), add_special_tokens=False).input_ids
    right.append(tokenizer.eos_token_id)
    if len(left) > max_input or len(right) > max_target:
        return None
    return {"input_ids": left + right, "attention_mask": [1] * (len(left) + len(right)),
            "labels": [-100] * len(left) + right}


def prepare(paths, tokenizer, max_examples, max_input, max_target):
    from span_editor.full_edit_v42 import validate_program

    examples, counts = [], Counter()
    selected = hashlib.sha256()
    per_shard = math.ceil(max_examples / len(paths))
    for path in paths:
        shard = require_train_shard(path)
        selected_here = 0
        for row in read_tfrecord(path):
            counts["seen"] += 1
            try:
                full, status = validate_program(row["inputs"], row["targets"])
                if status != "valid":
                    counts["bad_publisher_record"] += 1
                    continue
                example = encode(tokenizer, row["inputs"], row["targets"],
                                 max_input, max_target)
            except ValueError:
                counts["bad_publisher_record"] += 1
                continue
            if example is None:
                counts["over_token_budget"] += 1
                continue
            examples.append(example)
            selected.update(f"{shard}:".encode())
            selected.update(hashlib.sha256(row["inputs"].encode()).digest())
            counts["selected"] += 1
            selected_here += 1
            if counts["selected"] % 1000 == 0:
                print(f"V42 PREPARE selected={counts['selected']} seen={counts['seen']}", flush=True)
            if selected_here >= per_shard or len(examples) >= max_examples:
                break
    return examples, dict(counts), selected.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-shards", nargs="+", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--max-examples", type=int, default=60000)
    ap.add_argument("--max-input-tokens", type=int, default=1024)
    ap.add_argument("--max-target-tokens", type=int, default=384)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--resume-auto", action="store_true")
    args = ap.parse_args()
    if min(args.max_examples, args.max_input_tokens, args.max_target_tokens,
           args.steps, args.save_steps) < 1:
        ap.error("all budgets must be positive")
    paths = [path.resolve() for path in args.train_shards]
    if len(paths) != len(set(paths)):
        ap.error("duplicate train shard")
    try:
        indices = [require_train_shard(path) for path in paths]
    except ValueError as error:
        ap.error(str(error))
    if indices != sorted(set(indices)):
        ap.error("train shards must be in increasing order")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    examples, counts, selection_hash = prepare(
        paths, tokenizer, args.max_examples, args.max_input_tokens, args.max_target_tokens)
    if not examples:
        ap.error("no trainable examples")
    if args.steps * 4 > len(examples) * 2:
        ap.error("requested steps would replay examples over twice; lower --steps")
    protocol = {
        "role": "v42_official_fruit_full_edit_train_only", "model": args.model,
        "train_shards": [str(p) for p in paths],
        "sha256": {str(p): sha256(p) for p in paths},
        "selection_sha256": selection_hash, "counts": counts,
        "max_input_tokens": args.max_input_tokens,
        "max_target_tokens": args.max_target_tokens,
        "max_examples": args.max_examples, "steps": args.steps,
        "save_steps": args.save_steps, "seed": args.seed,
        "code_sha256": sha256(Path(__file__)),
        "format_sha256": sha256(Path(__file__).with_name("full_edit_v42.py")),
        "warning": "Train silver; gold_test is reserved strictly for final evaluation."}
    args.output.mkdir(parents=True, exist_ok=True)
    file = args.output / "protocol.json"
    if file.exists() and json.loads(file.read_text(encoding="utf-8")) != protocol:
        ap.error("output contains a different protocol")
    file.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)
    if args.prepare_only:
        return
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, BitsAndBytesConfig,
                              Trainer, TrainingArguments, set_seed)

    if not torch.cuda.is_available():
        ap.error("CUDA GPU required")
    checkpoints, latest = complete_checkpoint(args.output / "trainer_state")
    if checkpoints and not args.resume_auto:
        ap.error("checkpoints exist; pass --resume-auto")
    if checkpoints and latest is None:
        ap.error("no complete checkpoint to resume")
    set_seed(args.seed)
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    base = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=quant, device_map={"": 0},
        attn_implementation="sdpa")
    base.config.use_cache = False
    model = get_peft_model(prepare_model_for_kbit_training(base), LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM"))
    settings = TrainingArguments(
        output_dir=str(args.output / "trainer_state"), max_steps=args.steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=3e-5, warmup_ratio=0.03, lr_scheduler_type="cosine",
        logging_steps=10, save_strategy="steps", save_steps=args.save_steps,
        save_total_limit=3, report_to="none", remove_unused_columns=False,
        seed=args.seed, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit",
        max_grad_norm=0.3, dataloader_num_workers=0)
    trainer = Trainer(model=model, args=settings, train_dataset=examples,
                      data_collator=collator(tokenizer.pad_token_id),
                      processing_class=tokenizer)
    print(f"V42 TRAIN {len(examples)} examples {args.steps} steps; resume={latest}", flush=True)
    metrics = trainer.train(resume_from_checkpoint=str(latest) if latest else None).metrics
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
