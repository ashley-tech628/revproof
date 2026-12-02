"""Repair V29 decoder supervision: target phrase followed by explicit EOS."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.train_locator_v16 import select_training
from span_editor.train_t5gemma_v29 import complete_checkpoint, training_example
from span_editor.v2_data import load as load_v2


def encode_target(tokenizer, target):
    """T5Gemma decoder starts at BOS; labels must end with EOS."""
    if tokenizer.eos_token_id is None:
        raise ValueError("tokenizer has no EOS token")
    ids = tokenizer(target, add_special_tokens=False).input_ids
    if not ids or len(ids) > 95:
        return None
    return ids + [tokenizer.eos_token_id]


def prepare(edits, tokenizer, max_input):
    encoded, counts = [], Counter()
    for n, edit in enumerate(edits, 1):
        sample, status = training_example(edit)
        counts[status] += 1
        if sample is None:
            continue
        prompt, target = sample
        source = tokenizer(prompt, add_special_tokens=True, truncation=False).input_ids
        labels = encode_target(tokenizer, target)
        if len(source) > max_input or labels is None:
            counts["over_token_limit"] += 1
            continue
        encoded.append({"input_ids": source, "attention_mask": [1] * len(source),
                        "labels": labels})
        if n == 1 or n % 500 == 0:
            print(f"V29B PREPARE {n}/{len(edits)} examples={len(encoded)}", flush=True)
    return encoded, dict(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("v2_train", "v10_train", "v2_dev", "parent_adapter", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--resume-auto", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.max_steps <= 1151:
        ap.error("max-steps must be 1..1151")
    parent = json.loads((args.parent_adapter.parent / "protocol.json").read_text(encoding="utf-8"))
    if (parent.get("role") != "v29_t5gemma_cited_replacement_pilot" or
            parent["v2_train_sha256"] != sha256(args.v2_train) or
            parent["v10_train_sha256"] != sha256(args.v10_train) or
            parent["v2_dev_sha256"] != sha256(args.v2_dev)):
        ap.error("V29 parent adapter does not match training inputs")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.parent_adapter)
    probe = tokenizer("short phrase", add_special_tokens=True).input_ids
    print(f"V29B tokenizer special-token probe: {probe}; "
          f"BOS={tokenizer.bos_token_id} EOS={tokenizer.eos_token_id}", flush=True)
    edits = select_training(args.v2_train, args.v10_train, 2000, 3000,
                            short_v10=True)
    dev_ids = {r["id"] for r in load_v2(args.v2_dev, "dev")}
    if any(r["id"] in dev_ids for r in edits):
        ap.error("training and development IDs overlap")
    examples, counts = prepare(edits, tokenizer, parent["max_input_tokens"])
    if len(examples) < 1000 or any(x["labels"][-1] != tokenizer.eos_token_id
                                   for x in examples):
        ap.error("invalid EOS-supervised training examples")
    protocol = {"role": "v29b_t5gemma_eos_repair_pilot",
                "model": parent["model"], "parent_protocol_sha256": sha256(args.parent_adapter.parent / "protocol.json"),
                "parent_adapter_sha256": sha256(args.parent_adapter / "adapter_model.safetensors"),
                "v2_dev_sha256": sha256(args.v2_dev),
                "v2_train_sha256": sha256(args.v2_train),
                "v10_train_sha256": sha256(args.v10_train),
                "prompt_sha256": parent["prompt_sha256"],
                "code_sha256": sha256(Path(__file__)),
                "max_input_tokens": parent["max_input_tokens"],
                "max_target_tokens": parent["max_target_tokens"],
                "examples": len(examples), "counts": counts,
                "steps": args.max_steps, "effective_batch_size": 4,
                "label_format": "target token IDs without BOS, explicit EOS"}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.is_file() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output protocol differs; choose another directory")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)
    if args.prepare_only or (args.output / "adapter" / "adapter_config.json").is_file():
        return
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed
    if not torch.cuda.is_available():
        ap.error("CUDA GPU required")
    set_seed(42)
    bf16 = torch.cuda.is_bf16_supported()
    base = AutoModelForSeq2SeqLM.from_pretrained(
        parent["model"], dtype=torch.bfloat16 if bf16 else torch.float16,
        low_cpu_mem_usage=True)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, args.parent_adapter, is_trainable=True)
    model.print_trainable_parameters()
    settings = TrainingArguments(
        output_dir=str(args.output / "trainer_state"), max_steps=args.max_steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=3e-5, warmup_ratio=0.03, lr_scheduler_type="linear",
        logging_steps=20, save_strategy="steps", save_steps=100,
        save_total_limit=2, report_to="none", remove_unused_columns=False,
        seed=42, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, optim="adamw_torch", max_grad_norm=0.3)
    trainer = Trainer(model=model, args=settings, train_dataset=examples,
                      data_collator=DataCollatorForSeq2Seq(
                          tokenizer, model=model, label_pad_token_id=-100),
                      processing_class=tokenizer)
    checkpoints, resume = complete_checkpoint(args.output / "trainer_state")
    if checkpoints and not args.resume_auto:
        ap.error("checkpoint exists; pass --resume-auto")
    if checkpoints and resume is None:
        ap.error("no complete checkpoint to resume")
    print(f"V29B TRAIN steps={args.max_steps} resume={resume}", flush=True)
    metrics = trainer.train(resume_from_checkpoint=str(resume) if resume else None).metrics
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    (args.output / "train_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
