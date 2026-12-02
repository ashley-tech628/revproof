"""Continue V21 Qwen3-14B on new, lexically evidence-supported short edits."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

from span_editor.common import sha256
from span_editor.evaluate_generator_v26 import checkpoint_file
from span_editor.focused_v19 import training_cases
from span_editor.locator_v16 import gold_span
from span_editor.train_candidate_v21 import collator, encode
from span_editor.train_locator_v16 import select_training
from span_editor.v2_data import load as load_v2


STOP = set("a an the of in on at for to and or by as is was are were from "
           "with who that this his her its it he she they".split())
WORD = re.compile(r"[a-z0-9]+")


def words(text):
    return set(WORD.findall(text.casefold()))


def supporting_reference_ids(edit):
    """Cited items containing every newly introduced content token."""
    if "old_span" in edit and "new_span" in edit:
        old, new = edit["old_span"], edit["new_span"]
    else:
        span = gold_span(edit)
        if span is None:
            return []
        index = edit.get("edit_index", edit.get("sentence_index"))
        old = edit["source_sentences"][index][span[0]:span[1]]
        new = span[2]
    novel = words(new) - words(old) - STOP
    refs = [i for i in edit.get("reference_ids", [])
            if isinstance(i, int) and 0 <= i < len(edit["evidence_items"])]
    if not novel:
        return []
    return [i for i in refs if novel <= words(edit["evidence_items"][i])]


def lexical_support(edit):
    """Conservative training filter; not a factual-support judgment."""
    return bool(supporting_reference_ids(edit))


def dev_ids(v2_dev, v10_dev):
    ids = {r["id"] for r in load_v2(v2_dev, "dev")}
    with v10_dev.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get("split") != "dev":
                    raise ValueError("V10 dev contains a non-dev row")
                ids.add(row["id"])
    return ids


def prepare(args, tokenizer):
    previous = select_training(args.v2_train, args.v10_train, 2000, 3000)
    old_ids = {r["id"] for r in previous}
    proposed = select_training(args.v2_train, args.v10_train,
                               args.max_v2_rows, args.max_v10_edits,
                               short_v10=True)
    held = dev_ids(args.v2_dev, args.v10_dev)
    if old_ids & held:
        raise ValueError("baseline training IDs overlap development")
    counts, examples, selected = Counter(), [], []
    for position, row in enumerate(proposed, 1):
        counts["scanned"] += 1
        if row["id"] in old_ids:
            counts["previous_v21_article"] += 1
            continue
        if row["id"] in held:
            raise ValueError("new training article overlaps development")
        supported_refs = supporting_reference_ids(row)
        if not supported_refs:
            counts["lexical_support_gap"] += 1
            continue
        training_row = {**row, "reference_ids": supported_refs + [
            i for i in row["reference_ids"] if i not in supported_refs]}
        cases = training_cases(training_row, max_variants=2)
        if not cases:
            counts["unusable_window_or_reference"] += 1
            continue
        encoded = []
        for messages, answer, kind in cases:
            item = encode(tokenizer, messages, answer,
                          args.max_input_tokens, args.max_target_tokens)
            if item is None:
                counts["over_token_limit"] += 1
            else:
                encoded.append((item, kind))
        if not any(k == "gold_positive" for _, k in encoded):
            counts["no_encoded_positive"] += 1
            continue
        if len(examples) + len(encoded) > args.max_examples:
            break
        selected.append(row["id"])
        counts["selected_" + ("v10" if row.get("source_dataset") ==
                              "FRUIT-WIKI-sentence-v10" else "v2")] += 1
        for item, kind in encoded:
            examples.append(item)
            counts[kind] += 1
        if len(selected) >= args.max_articles:
            break
        if position % 1000 == 0:
            print(f"V33 PREPARE {position}/{len(proposed)} articles={len(selected)} "
                  f"examples={len(examples)}", flush=True)
    if len(selected) < args.min_articles:
        raise ValueError(f"only {len(selected)} selected new articles; inspect filter")
    if counts["selected_v10"] < args.min_v10_articles:
        raise ValueError(f"only {counts['selected_v10']} added V10 articles; inspect sampling")
    if len(selected) != len(set(selected)):
        raise ValueError("selected training articles are duplicated")
    key_hash = hashlib.sha256("\n".join(map(str, selected)).encode()).hexdigest()
    return examples, selected, key_hash, dict(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("v2_train", "v2_dev", "v10_train", "v10_dev",
                 "base_adapter", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--max-v2-rows", type=int, default=4000)
    ap.add_argument("--max-v10-edits", type=int, default=12000)
    ap.add_argument("--max-articles", type=int, default=6000)
    ap.add_argument("--min-articles", type=int, default=1000)
    ap.add_argument("--min-v10-articles", type=int, default=500)
    ap.add_argument("--max-examples", type=int, default=12000)
    ap.add_argument("--max-input-tokens", type=int, default=512)
    ap.add_argument("--max-target-tokens", type=int, default=64)
    ap.add_argument("--max-planned-steps", type=int, default=3000)
    ap.add_argument("--save-steps", type=int, default=300)
    ap.add_argument("--logging-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--resume-auto", action="store_true")
    args = ap.parse_args()
    if min(args.max_v2_rows, args.max_v10_edits, args.max_articles,
           args.min_articles, args.min_v10_articles, args.max_examples, args.max_input_tokens,
           args.max_target_tokens, args.max_planned_steps,
           args.save_steps, args.logging_steps) < 1:
        ap.error("limits must be positive")
    base_protocol_path = args.base_adapter.parent / "protocol.json"
    if not (args.base_adapter / "adapter_config.json").is_file() or not base_protocol_path.is_file():
        ap.error("V21 base adapter and protocol are required")
    base_protocol = json.loads(base_protocol_path.read_text(encoding="utf-8"))
    format_file = Path(__file__).with_name("focused_v17.py")
    if (base_protocol.get("role") != "candidate_conditioned_generator_v21_pilot" or
            base_protocol.get("model") != "Qwen/Qwen3-14B" or
            base_protocol.get("v2_dev_sha256") != sha256(args.v2_dev) or
            base_protocol.get("format_sha256") != sha256(format_file)):
        ap.error("V21 adapter is not the paired Qwen3-14B baseline")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    examples, ids, key_hash, counts = prepare(args, tokenizer)
    steps = math.ceil(len(examples) / 4)
    if steps > args.max_planned_steps:
        ap.error(f"one pass requires {steps} steps, above budget")
    protocol = {
        "role": "v33_supported_qwen14_continuation",
        "model": "Qwen/Qwen3-14B",
        "base_adapter_sha256": sha256(checkpoint_file(args.base_adapter, "adapter_model")),
        "base_protocol_sha256": sha256(base_protocol_path),
        "v2_train_sha256": sha256(args.v2_train),
        "v10_train_sha256": sha256(args.v10_train),
        "v2_dev_sha256": sha256(args.v2_dev),
        "v10_dev_sha256": sha256(args.v10_dev),
        "selected_articles": len(ids), "selected_ids_sha256": key_hash,
        "examples": len(examples), "steps": steps,
        "counts": counts, "seed": args.seed,
        "max_input_tokens": args.max_input_tokens,
        "max_target_tokens": args.max_target_tokens,
        "format_sha256": sha256(format_file),
        "code_sha256": sha256(Path(__file__)),
        "warning": "Lexical overlap is a training filter, not proof of factual support.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.is_file() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output protocol changed; choose a new directory")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)
    if args.prepare_only:
        return
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, BitsAndBytesConfig,
                              Trainer, TrainingArguments, set_seed)
    if not torch.cuda.is_available():
        ap.error("CUDA GPU required")
    set_seed(args.seed)
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    base = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-14B", quantization_config=quant,
        device_map={"": 0}, attn_implementation="sdpa")
    base.config.use_cache = False
    model = PeftModel.from_pretrained(
        prepare_model_for_kbit_training(base), args.base_adapter,
        is_trainable=True)
    settings = TrainingArguments(
        output_dir=str(args.output / "trainer_state"), max_steps=steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=2e-5, warmup_ratio=0.03,
        lr_scheduler_type="linear", logging_steps=args.logging_steps,
        save_strategy="steps", save_steps=args.save_steps,
        save_total_limit=2, report_to="none", remove_unused_columns=False,
        seed=args.seed, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit",
        max_grad_norm=0.3, dataloader_num_workers=0)
    trainer = Trainer(model=model, args=settings, train_dataset=examples,
                      data_collator=collator(tokenizer.pad_token_id),
                      processing_class=tokenizer)
    checkpoints = sorted((args.output / "trainer_state").glob("checkpoint-*"),
                         key=lambda p: int(p.name.rsplit("-", 1)[-1]))
    complete = [p for p in checkpoints if
                not (p / "checkpoint-is-incomplete.txt").exists() and
                all((p / n).is_file() for n in
                    ("trainer_state.json", "optimizer.pt", "scheduler.pt")) and
                any((p / n).is_file() for n in
                    ("adapter_model.safetensors", "adapter_model.bin"))]
    resume = complete[-1] if args.resume_auto and complete else None
    if args.resume_auto and checkpoints and resume is None:
        ap.error("checkpoint folders exist but none is complete")
    print(f"V33 TRAIN {len(examples)} examples, {steps} steps", flush=True)
    metrics = trainer.train(resume_from_checkpoint=str(resume) if resume else None).metrics
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    (args.output / "train_metrics.json").write_text(json.dumps(metrics, indent=2),
                                                       encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
