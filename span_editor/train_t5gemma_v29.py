"""Train a cited-evidence, bounded-span T5Gemma replacement generator."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from span_editor.common import sha256
from span_editor.fusion_v27 import t5_prompt
from span_editor.locator_v16 import gold_span, positive_reference
from span_editor.train_locator_v16 import select_training
from span_editor.v2_data import load as load_v2


def training_example(edit):
    span = gold_span(edit)
    if span is None:
        return None, "unreconstructable"
    a, b, target = span
    if not target or len(target) > 80 or "\n" in target or b - a > 80:
        return None, "long_span"
    references = [e for e in edit["reference_ids"]
                  if 0 <= e < len(edit["evidence_items"]) and
                  edit["evidence_items"][e] and positive_reference(edit, e)]
    if not references:
        return None, "no_surface_supported_citation"
    location = {"sentence_index": edit.get("edit_index", edit.get("sentence_index")),
                "start": a, "end": b, "evidence_id": references[0]}
    return (t5_prompt(edit, location), target), "usable"


def prepare(edits, tokenizer, max_input, max_target):
    encoded, counts = [], Counter()
    keys = hashlib.sha256()
    for n, edit in enumerate(edits, 1):
        keys.update(f"{edit['id']}:{edit.get('edit_index', edit.get('sentence_index'))}\n".encode())
        sample, status = training_example(edit)
        counts[status] += 1
        if sample is None:
            continue
        prompt, target = sample
        source = tokenizer(prompt, add_special_tokens=True, truncation=False).input_ids
        labels = tokenizer(target, add_special_tokens=True, truncation=False).input_ids
        if len(source) > max_input or len(labels) > max_target:
            counts["over_token_limit"] += 1
            continue
        encoded.append({"input_ids": source, "attention_mask": [1] * len(source),
                        "labels": labels})
        if n == 1 or n % 500 == 0:
            print(f"V29 PREPARE {n}/{len(edits)} examples={len(encoded)}", flush=True)
    return encoded, dict(counts), keys.hexdigest()


def collate(tokenizer, model=None):
    from transformers import DataCollatorForSeq2Seq
    return DataCollatorForSeq2Seq(tokenizer, model=model, padding=True,
                                 label_pad_token_id=-100)


def complete_checkpoint(root):
    checkpoints = sorted(root.glob("checkpoint-*"),
                         key=lambda p: int(p.name.rsplit("-", 1)[-1]))
    complete = [p for p in checkpoints
                if all((p / f).is_file() for f in
                       ("trainer_state.json", "optimizer.pt", "scheduler.pt")) and
                any((p / f).is_file() for f in
                    ("adapter_model.safetensors", "adapter_model.bin")) and
                not (p / "checkpoint-is-incomplete.txt").exists()]
    return checkpoints, complete[-1] if complete else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("v2_train", "v10_train", "v2_dev", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--model", default="google/t5gemma-l-l-ul2-it")
    ap.add_argument("--max-v2-rows", type=int, default=2000)
    ap.add_argument("--max-v10-edits", type=int, default=3000)
    ap.add_argument("--max-input-tokens", type=int, default=768)
    ap.add_argument("--max-target-tokens", type=int, default=96)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--logging-steps", type=int, default=20)
    ap.add_argument("--resume-auto", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if min(args.max_v2_rows, args.max_v10_edits, args.max_input_tokens,
           args.max_target_tokens, args.save_steps, args.logging_steps) < 1:
        ap.error("limits must be positive")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    edits = select_training(args.v2_train, args.v10_train,
                            args.max_v2_rows, args.max_v10_edits,
                            short_v10=True)
    dev_ids = {row["id"] for row in load_v2(args.v2_dev, "dev")}
    if any(row["id"] in dev_ids for row in edits):
        ap.error("train and development article IDs overlap")
    examples, counts, keys_hash = prepare(
        edits, tokenizer, args.max_input_tokens, args.max_target_tokens)
    if len(examples) < 1000:
        ap.error(f"only {len(examples)} usable training examples")
    steps = math.ceil(len(examples) / 4)
    protocol = {"role": "v29_t5gemma_cited_replacement_pilot",
                "model": args.model, "selected_edits": len(edits),
                "examples": len(examples), "steps": steps,
                "keys_sha256": keys_hash,
                "v2_train_sha256": sha256(args.v2_train),
                "v10_train_sha256": sha256(args.v10_train),
                "v2_dev_sha256": sha256(args.v2_dev),
                "prompt_sha256": sha256(Path(__file__).with_name("fusion_v27.py")),
                "code_sha256": sha256(Path(__file__)),
                "max_input_tokens": args.max_input_tokens,
                "max_target_tokens": args.max_target_tokens,
                "effective_batch_size": 4, "save_steps": args.save_steps,
                "seed": 42, "counts": counts}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.exists() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("training protocol changed; use a new output directory")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)
    if args.prepare_only or (args.output / "adapter" / "adapter_config.json").is_file():
        return
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSeq2SeqLM, Trainer, TrainingArguments, set_seed
    if not torch.cuda.is_available():
        ap.error("CUDA GPU required")
    set_seed(42)
    bf16 = torch.cuda.is_bf16_supported()
    base = AutoModelForSeq2SeqLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if bf16 else torch.float16,
        low_cpu_mem_usage=True)
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "v_proj"], task_type="SEQ_2_SEQ_LM"))
    model.print_trainable_parameters()
    settings = TrainingArguments(
        output_dir=str(args.output / "trainer_state"), max_steps=steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=1e-4, warmup_ratio=0.03, lr_scheduler_type="linear",
        logging_steps=args.logging_steps, save_strategy="steps",
        save_steps=args.save_steps, save_total_limit=2,
        report_to="none", remove_unused_columns=False, seed=42,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, optim="adamw_torch", max_grad_norm=0.3)
    trainer = Trainer(model=model, args=settings, train_dataset=examples,
                      data_collator=collate(tokenizer, model),
                      processing_class=tokenizer)
    checkpoints, resume = complete_checkpoint(args.output / "trainer_state")
    if checkpoints and not args.resume_auto:
        ap.error("checkpoint exists; pass --resume-auto")
    if checkpoints and resume is None:
        ap.error("no complete checkpoint to resume")
    print(f"V29 TRAIN examples={len(examples)} steps={steps} resume={resume}", flush=True)
    metrics = trainer.train(resume_from_checkpoint=str(resume) if resume else None).metrics
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    (args.output / "train_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
