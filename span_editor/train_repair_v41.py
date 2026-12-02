"""Continue V21 Qwen3-14B on real draft-to-silver local repairs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from span_editor.collect_repair_v41 import cohort
from span_editor.common import sha256
from span_editor.evaluate_generator_v26 import checked_adapter, checkpoint_file
from span_editor.relation_gate_v36 import relation_gate
from span_editor.repair_v41 import apply_answer, messages, minimal_patch
from span_editor.train_candidate_v21 import collator, encode
from span_editor.train_sentence_v36 import complete_checkpoint
from span_editor.train_supported_v33 import supporting_reference_ids


def read_drafts(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def split_id(identifier):
    """Deterministic article-level 90/10 split, independent of row order."""
    return "held" if int.from_bytes(hashlib.sha256(
        f"v41-held:{identifier}".encode()).digest()[:4], "big") % 10 == 0 else "train"


def cases(rows, drafts, tokenizer, max_input, max_target):
    if len(drafts) > len(rows) or [r["id"] for r in drafts] != [r["id"] for r in rows[:len(drafts)]]:
        raise ValueError("draft IDs/order differ from the disjoint cohort")
    train, held, audit, counts = [], [], [], Counter()
    for row, saved in zip(rows, drafts):
        if "draft" not in saved:
            counts["no_draft"] += 1
            continue
        loc = saved["location"]
        if (loc["sentence_index"] != row["edit_index"] or
                loc["evidence_id"] not in row["reference_ids"]):
            raise ValueError(f"draft location/citation changed for {row['id']}")
        evidence = row["evidence_items"][loc["evidence_id"]]
        old = row["source_sentences"][row["edit_index"]]
        target = row["replacement"]
        patch = minimal_patch(saved["draft"], target)
        if patch is None:
            counts["patch_too_large_or_ambiguous"] += 1
            continue
        if loc["evidence_id"] not in supporting_reference_ids(row):
            counts["novel_fact_not_in_cited_evidence"] += 1
            continue
        if "[HEADER]" in evidence and not relation_gate(old, target, evidence)[0]:
            counts["table_relation_unverified"] += 1
            continue
        reconstructed, status = apply_answer(patch, saved["draft"], evidence)
        if reconstructed != target:
            counts["patch_validation_" + status] += 1
            continue
        encoded = encode(tokenizer, messages(old, saved["draft"], evidence,
                                             loc["evidence_id"]),
                         json.dumps(patch, ensure_ascii=False, separators=(",", ":")),
                         max_input, max_target)
        if encoded is None:
            counts["over_token_budget"] += 1
            continue
        partition = split_id(row["id"])
        (train if partition == "train" else held).append(encoded)
        counts[f"{partition}_{patch['decision'].lower()}"] += 1
        audit.append({"id": row["id"], "partition": partition,
                      "old_sentence": old, "draft": saved["draft"],
                      "evidence": evidence, "target": target, "patch": patch,
                      "human_support": "", "human_old_fact_removed": "",
                      "human_note": ""})
    audit.sort(key=lambda x: hashlib.sha256(f"v41-audit:{x['id']}".encode()).digest())
    return train, held, audit[:80], dict(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("v2_train", "v10_train", "v2_dev", "drafts", "base_adapter", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--max-input-tokens", type=int, default=768)
    ap.add_argument("--max-target-tokens", type=int, default=192)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--resume-auto", action="store_true")
    args = ap.parse_args()
    if min(args.max_input_tokens, args.max_target_tokens, args.steps, args.save_steps) < 1:
        ap.error("limits must be positive")
    checked_adapter(args.base_adapter, args.v2_dev)
    draft_protocol = args.drafts.parent / "protocol.json"
    if not draft_protocol.is_file():
        ap.error("draft protocol missing")
    dp = json.loads(draft_protocol.read_text(encoding="utf-8"))
    if (dp.get("role") != "v41_real_drafts_train_only" or
            dp["sha256"].get(str(args.base_adapter.parent / "protocol.json")) !=
            sha256(args.base_adapter.parent / "protocol.json") or
            dp["sha256"].get(str(checkpoint_file(args.base_adapter, "adapter_model"))) !=
            sha256(checkpoint_file(args.base_adapter, "adapter_model"))):
        ap.error("drafts were made with another baseline adapter")
    rows = cohort(args.v2_train, args.v10_train, args.v2_dev, dp["cohort_size"])
    if [r["id"] for r in rows] != dp["ids"]:
        ap.error("cohort changed since draft collection")
    drafts = read_drafts(args.drafts)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    train, held, audit, counts = cases(rows, drafts, tok,
                                       args.max_input_tokens, args.max_target_tokens)
    if (len(train) < 100 or len(held) < 10 or
            counts.get("train_replace", 0) < 100 or
            counts.get("train_keep", 0) < 20):
        ap.error(f"insufficient repair/held cases; counts={counts}")
    files = [args.drafts, draft_protocol, args.base_adapter.parent / "protocol.json",
             checkpoint_file(args.base_adapter, "adapter_model"),
             Path(__file__), Path(__file__).with_name("repair_v41.py")]
    protocol = {"role": "v41_real_draft_local_repair_qwen14", "model": "Qwen/Qwen3-14B",
                "sha256": {str(path): sha256(path) for path in files},
                "examples": {"train": len(train), "held": len(held)},
                "steps": args.steps, "save_steps": args.save_steps,
                "seed": args.seed, "max_input_tokens": args.max_input_tokens,
                "max_target_tokens": args.max_target_tokens, "counts": counts,
                "warning": "Silver corrections need human support review; held split is train articles only."}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.exists() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output has another protocol; use a fresh directory")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    with (args.output / "manual_audit80.jsonl").open("w", encoding="utf-8") as stream:
        for item in audit:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps(protocol, indent=2), flush=True)
    if args.prepare_only:
        return
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, BitsAndBytesConfig,
                              Trainer, TrainingArguments, set_seed)
    if not torch.cuda.is_available():
        ap.error("CUDA GPU required")
    paths, checkpoint = complete_checkpoint(args.output / "trainer_state")
    if paths and not args.resume_auto:
        ap.error("checkpoints exist; pass --resume-auto")
    if paths and checkpoint is None:
        ap.error("no complete checkpoint found")
    set_seed(args.seed)
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    base = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-14B", quantization_config=quant, device_map={"": 0},
        attn_implementation="sdpa")
    base.config.use_cache = False
    model = PeftModel.from_pretrained(
        prepare_model_for_kbit_training(base), args.base_adapter, is_trainable=True)
    settings = TrainingArguments(
        output_dir=str(args.output / "trainer_state"), max_steps=args.steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=8e-6, warmup_ratio=0.03, lr_scheduler_type="cosine",
        logging_steps=10, save_strategy="steps", save_steps=args.save_steps,
        save_total_limit=3, report_to="none", remove_unused_columns=False,
        seed=args.seed, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit",
        max_grad_norm=0.3, dataloader_num_workers=0)
    trainer = Trainer(model=model, args=settings, train_dataset=train,
                      data_collator=collator(tok.pad_token_id), processing_class=tok)
    print(f"V41 TRAIN examples={len(train)} held={len(held)} steps={args.steps} "
          f"resume={checkpoint}", flush=True)
    metrics = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None).metrics
    trainer.save_model(str(args.output / "adapter"))
    tok.save_pretrained(str(args.output / "adapter"))
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
