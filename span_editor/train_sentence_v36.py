"""Prepare and briefly continue the V21 Qwen3-14B adapter for sentence replacement."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from span_editor.common import sha256
from span_editor.evaluate_generator_v26 import checked_adapter, checkpoint_file
from span_editor.focused_sentence_v36 import prompt_messages
from span_editor.locator_v16 import gold_span, positive_reference
from span_editor.relation_gate_v36 import relation_gate
from span_editor.table_alignment_v36 import align_table_row
from span_editor.train_candidate_v21 import collator, encode
from span_editor.train_locator_v16 import select_training
from span_editor.train_supported_v33 import dev_ids


WORD = re.compile(r"[a-z0-9]+")
NUMBER = re.compile(r"\d+(?:[.,/–-]\d+)*")
STOP = set("a an the of in on at for to and or by as is was are were from "
           "with who that this his her its it he she they it its into after before".split())
RELATION = re.compile(r"\b(?:loan|league|club|team|joined|plays?|played|moved|signed|"
                      r"transfer|debut|season)\b", re.I)


def tokens(value):
    return set(WORD.findall(value.casefold())) - STOP


def eligible(edit):
    """Surface curation only; a separate human audit judges actual support."""
    if edit.get("source_dataset") not in {"FRUIT-WIKI-span-v2", "FRUIT-WIKI-sentence-v10"}:
        return None, "wrong_dataset"
    index = edit.get("edit_index", edit.get("sentence_index"))
    if not isinstance(index, int) or not 0 <= index < len(edit["source_sentences"]):
        return None, "bad_index"
    old, new = edit["source_sentences"][index], edit["replacement"]
    if not old or not new or old == new or len(new) > 650:
        return None, "not_bounded_replacement"
    span = gold_span(edit)
    if span is None or span[1] - span[0] > 80:
        return None, "missing_short_span"
    refs = [i for i in dict.fromkeys(edit.get("reference_ids", []))
            if isinstance(i, int) and 0 <= i < len(edit["evidence_items"])
            and edit["evidence_items"][i] and positive_reference(edit, i)]
    if not refs:
        return None, "no_cited_positive_evidence"
    novel = tokens(new) - tokens(old)
    refs = [i for i in refs if novel and novel <= tokens(edit["evidence_items"][i])]
    if not refs:
        return None, "novel_tokens_missing_from_evidence"
    # In this controlled pilot inference uses exactly one saved evidence item.
    # Select a training citation that individually contains the surface update.
    new_numbers = set(NUMBER.findall(new)) - set(NUMBER.findall(old))
    refs = [i for i in refs if new_numbers <= set(NUMBER.findall(edit["evidence_items"][i]))]
    if not refs:
        return None, "new_number_missing_from_evidence"
    # Require a plausible subject anchor in the cited item. This deliberately
    # abstains on some paraphrases; it is not an entailment test.
    anchors = {x for x in tokens(old) if len(x) >= 4 and not x.isdigit()}
    refs = [i for i in refs if anchors & tokens(edit["evidence_items"][i])]
    if not refs:
        return None, "no_old_subject_anchor"
    refs = [i for i in refs if "[HEADER]" not in edit["evidence_items"][i] or
            align_table_row(edit["evidence_items"][i])["status"] == "aligned"]
    if not refs:
        return None, "unreliable_table_alignment"
    accepted = [(i, relation_gate(old, new, edit["evidence_items"][i])) for i in refs]
    refs = [i for i, (ok, _) in accepted if ok]
    if not refs:
        return None, "relation_gate_" + accepted[0][1][1]
    refs = refs[:2]
    kind = "table" if "[HEADER]" in edit["evidence_items"][refs[0]] else "prose"
    removed = bool(RELATION.search(old) and old != new and
                   tokens(old) - tokens(new))
    return {"index": index, "span": span, "refs": refs,
            "kind": kind, "numeric": bool(new_numbers),
            "old_relation_removed_proxy": removed}, None


def examples_for(edit, detail, tokenizer, max_input, max_target):
    source = {"source_sentences": edit["source_sentences"],
              "evidence_items": edit["evidence_items"]}
    a, b, _ = detail["span"]
    for evidence_id in detail["refs"]:
        location = {"sentence_index": detail["index"], "start": a, "end": b,
                    "evidence_id": evidence_id}
        messages = prompt_messages(source, location)
        encoded = encode(tokenizer, messages, edit["replacement"], max_input, max_target)
        if encoded is not None:
            return encoded, location
    return None, None


def strict_transfer(edit, detail):
    """Conservative player-to-destination subset for a short pilot."""
    if detail["kind"] != "table":
        return None, "not_explicit_transfer_table"
    old = edit["source_sentences"][detail["index"]]
    new = edit["replacement"].strip()
    if not new.endswith((".", "!", "?")) or re.search(
            r"\b(?:plays for as|plays as a or|who plays[^.]*who plays)\b", new, re.I):
        return None, "malformed_replacement"
    if not (tokens(old) - tokens(new)):
        return None, "no_old_content_removed"
    matching = []
    for evidence_id in detail["refs"]:
        item = edit["evidence_items"][evidence_id]
        aligned = align_table_row(item)
        if aligned["status"] != "aligned" or not re.search(
                r"\b(?:transfers out|players out|released)\b", aligned["title"], re.I):
            continue
        fields = aligned["fields"]
        if not any(re.fullmatch(r"(?:name|player)", f["header"], re.I)
                   and f["value"] for f in fields):
            continue
        targets = [f["value"] for f in fields
                   if re.fullmatch(r"(?:to|joined)", f["header"], re.I)
                   and f["value"]]
        if not any(tokens(target) <= tokens(new) and
                   not tokens(target) <= tokens(old) for target in targets):
            continue
        if any(re.search(r"\bloan\b", f["value"], re.I)
               for f in fields if f["header"].casefold() in {"fee", "notes/fee"}):
            continue
        matching.append(evidence_id)
    if not matching:
        return None, "no_explicit_player_destination"
    return {**detail, "refs": matching, "kind": "table"}, None


def prepare(args, tokenizer):
    edits = select_training(args.v2_train, args.v10_train,
                            args.max_v2_rows, args.max_v10_edits, short_v10=True)
    held = dev_ids(args.v2_dev, args.v10_dev)
    buckets, counts = defaultdict(list), Counter()
    for position, edit in enumerate(edits, 1):
        counts["scanned"] += 1
        if edit["id"] in held:
            raise ValueError("training article overlaps development")
        detail, reason = eligible(edit)
        if detail is None:
            counts[reason] += 1
            continue
        if args.strict_transfer:
            detail, reason = strict_transfer(edit, detail)
            if detail is None:
                counts[reason] += 1
                continue
        encoded, location = examples_for(edit, detail, tokenizer,
                                         args.max_input_tokens, args.max_target_tokens)
        if encoded is None:
            counts["over_token_limit"] += 1
            continue
        key = hashlib.sha256(f"v36:{args.seed}:{edit['id']}".encode()).digest()
        bucket = (detail["kind"], detail["old_relation_removed_proxy"],
                  detail["numeric"])
        sample = {"id": edit["id"], "dataset": edit["source_dataset"],
                  "old_sentence": edit["source_sentences"][detail["index"]],
                  "silver_sentence": edit["replacement"],
                  "previous_sentence": edit["source_sentences"][detail["index"] - 1]
                      if detail["index"] > 0 else "",
                  "next_sentence": edit["source_sentences"][detail["index"] + 1]
                      if detail["index"] + 1 < len(edit["source_sentences"]) else "",
                  "location": location,
                  "raw_evidence": edit["evidence_items"][location["evidence_id"]],
                  "aligned": align_table_row(edit["evidence_items"][location["evidence_id"]]),
                  "stratum": {"kind": detail["kind"],
                              "numeric": detail["numeric"],
                              "old_relation_removed_proxy": detail["old_relation_removed_proxy"]},
                  "manual_support": "", "manual_old_fact_removed": "", "manual_note": ""}
        buckets[bucket].append((key, encoded, sample))
        if position % 2000 == 0:
            print(f"V36 PREPARE {position}/{len(edits)} eligible="
                  f"{sum(map(len, buckets.values()))}", flush=True)
    for bucket in buckets:
        buckets[bucket].sort(key=lambda x: x[0])
    # Round robin keeps tables, prose, numerics, and old-relation cases visible
    # while allowing scarce strata to empty naturally.
    ordered = sorted(buckets, key=lambda b: (b[0] != "table", not b[1], not b[2]))
    selected = []
    pointers = {b: 0 for b in ordered}
    while len(selected) < args.max_articles:
        progressed = False
        for bucket in ordered:
            pointer = pointers[bucket]
            if pointer < len(buckets[bucket]):
                selected.append(buckets[bucket][pointer])
                pointers[bucket] += 1
                progressed = True
                if len(selected) == args.max_articles:
                    break
        if not progressed:
            break
    if len(selected) < args.min_articles:
        raise ValueError(f"only {len(selected)} selected; see filter counts {dict(counts)}")
    samples = [s for _, _, s in selected]
    if len({s["id"] for s in samples}) != len(samples):
        raise ValueError("training articles are not unique")
    for sample in samples:
        counts["selected_" + sample["stratum"]["kind"]] += 1
        counts["selected_numeric"] += sample["stratum"]["numeric"]
        counts["selected_old_relation_removed_proxy"] += sample["stratum"]["old_relation_removed_proxy"]
    audit_version = "v36c" if args.strict_transfer else "v36b"
    sample50 = sorted(samples, key=lambda s: hashlib.sha256(
        f"{audit_version}-audit:{s['id']}".encode()).digest())[:50]
    return [e for _, e, _ in selected], samples, sample50, dict(counts)


def complete_checkpoint(directory):
    paths = sorted(directory.glob("checkpoint-*"),
                   key=lambda p: int(p.name.rsplit("-", 1)[-1]))
    complete = [p for p in paths if not (p / "checkpoint-is-incomplete.txt").exists()
                and all((p / n).is_file() for n in
                        ("adapter_config.json", "trainer_state.json",
                         "optimizer.pt", "scheduler.pt"))
                and any((p / n).is_file() for n in
                        ("adapter_model.safetensors", "adapter_model.bin"))]
    return paths, complete[-1] if complete else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("v2_train", "v2_dev", "v10_train", "v10_dev", "base_adapter", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--max-v2-rows", type=int, default=9000)
    ap.add_argument("--max-v10-edits", type=int, default=14000)
    ap.add_argument("--min-articles", type=int, default=2000)
    ap.add_argument("--max-articles", type=int, default=3000)
    ap.add_argument("--max-input-tokens", type=int, default=512)
    ap.add_argument("--max-target-tokens", type=int, default=128)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=47)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--strict-transfer", action="store_true")
    ap.add_argument("--resume-auto", action="store_true")
    args = ap.parse_args()
    if min(args.max_v2_rows, args.max_v10_edits, args.min_articles,
           args.max_articles, args.max_input_tokens, args.max_target_tokens,
           args.steps, args.save_steps) < 1 or args.min_articles > args.max_articles:
        ap.error("invalid positive limits")
    checked_adapter(args.base_adapter, args.v2_dev)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    examples, selected, audit, counts = prepare(args, tokenizer)
    protocol = {"role": "v36_short_sentence_qwen14_continuation",
                "model": "Qwen/Qwen3-14B", "operation": "REPLACE_SENTENCE",
                "base_adapter_sha256": sha256(checkpoint_file(args.base_adapter, "adapter_model")),
                "base_protocol_sha256": sha256(args.base_adapter.parent / "protocol.json"),
                "source_sha256": {str(p): sha256(p) for p in
                                  (args.v2_train, args.v2_dev, args.v10_train, args.v10_dev)},
                "selected_ids_sha256": hashlib.sha256("\n".join(
                    str(s["id"]) for s in selected).encode()).hexdigest(),
                "selected_articles": len(selected), "steps": args.steps,
                "strict_transfer": args.strict_transfer,
                "effective_batch_size": 4,
                "maximum_example_presentations": args.steps * 4,
                "save_steps": args.save_steps, "seed": args.seed,
                "max_input_tokens": args.max_input_tokens,
                "max_target_tokens": args.max_target_tokens,
                "format_sha256": sha256(Path(__file__).with_name("focused_sentence_v36.py")),
                "alignment_sha256": sha256(Path(__file__).with_name("table_alignment_v36.py")),
                "relation_gate_sha256": sha256(Path(__file__).with_name("relation_gate_v36.py")),
                "code_sha256": sha256(Path(__file__)), "counts": counts,
                "warning": "Lexical screening is not evidence entailment; review audit sample."}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.is_file() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output protocol changed; choose a fresh directory")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    with (args.output / "manual_train_audit50.jsonl").open("w", encoding="utf-8") as stream:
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
        ap.error("checkpoint exists; use --resume-auto")
    if paths and checkpoint is None:
        ap.error("checkpoint folders exist but none is complete")
    set_seed(args.seed)
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    base = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-14B", quantization_config=quant,
        device_map={"": 0}, attn_implementation="sdpa")
    base.config.use_cache = False
    model = PeftModel.from_pretrained(
        prepare_model_for_kbit_training(base), args.base_adapter, is_trainable=True)
    settings = TrainingArguments(
        output_dir=str(args.output / "trainer_state"), max_steps=args.steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=1e-5, warmup_ratio=0.03, lr_scheduler_type="linear",
        logging_steps=10, save_strategy="steps", save_steps=args.save_steps,
        save_total_limit=3, report_to="none", remove_unused_columns=False,
        seed=args.seed, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit",
        max_grad_norm=0.3, dataloader_num_workers=0)
    trainer = Trainer(model=model, args=settings, train_dataset=examples,
                      data_collator=collator(tokenizer.pad_token_id),
                      processing_class=tokenizer)
    print(f"V36 TRAIN {len(examples)} examples, {args.steps} steps; "
          f"resume={checkpoint}", flush=True)
    metrics = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None).metrics
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    (args.output / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
