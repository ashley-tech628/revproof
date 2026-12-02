"""Continue V2's original short-span task with new full-corpus edits and replay.

The V2 adapter, prompt, target type, and 80-character span cap are retained.
Expanded V11 windows and sentence-level targets are deliberately excluded.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from fruit_span import prompt
from span_editor.full_edits_v10 import sha256
from span_editor.train_infiller_v2 import referenced_view
from span_editor.train_updater_v4 import IndexedJsonlDataset, encode
from span_editor.train_v10 import select_rows
from span_editor.train_window_v11 import adapter_weights
from span_editor.v2_data import load
from span_editor.window_v11 import choose_evidence, minimal_window


def short_window(old, new, max_chars=80, min_retained=0.4):
    """Find a copy-preserving V2-sized edit with no boundary whitespace."""
    candidate = minimal_window(old, new)
    if candidate is None:
        return None
    start, end, phrase = candidate
    while start < end and phrase and old[start].isspace() and old[start] == phrase[0]:
        start += 1
        phrase = phrase[1:]
    while start < end and phrase and old[end - 1].isspace() and old[end - 1] == phrase[-1]:
        end -= 1
        phrase = phrase[:-1]
    if (not phrase.strip() or not old[start:end].strip() or
            max(end - start, len(phrase)) > max_chars or
            (len(old) - (end - start)) / len(old) < min_retained):
        return None
    if old[:start] + phrase + old[end:] != new:
        raise ValueError("short edit failed exact reconstruction")
    return start, end, phrase


def new_example(row, max_chars):
    candidate = short_window(row["old"], row["replacement"], max_chars)
    if candidate is None:
        return None
    evidence_id = choose_evidence(row)
    if evidence_id is None:
        return None
    start, end, phrase = candidate
    context = row["source_sentences"]
    index = row["sentence_index"]
    cited = [evidence_id] + [i for i in row["reference_ids"] if i != evidence_id]
    evidence = " ".join(f"({i}) {row['evidence_items'][i]}" for i in cited[:3])
    draft = {"old": row["old"],
             "previous": context[index - 1] if index else "",
             "next": context[index + 1] if index + 1 < len(context) else "",
             "evidence": evidence}
    return prompt(draft, start, end), phrase


def prepare(v2_rows, new_rows, tokenizer, destination, max_input, max_target,
            max_chars):
    counts = Counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as output:
        for row in v2_rows:
            counts["replay_selected"] += 1
            view = referenced_view(row)
            if view is None:
                counts["replay_no_reference"] += 1
                continue
            encoded = encode(tokenizer, prompt(view), row["new_span"],
                             max_input, max_target)
            if encoded is None:
                counts["replay_token_limit"] += 1
                continue
            output.write((json.dumps(encoded, separators=(",", ":")) + "\n").encode())
            counts["replay_encoded"] += 1
        for index, row in enumerate(new_rows, 1):
            counts["new_selected"] += 1
            if short_window(row["old"], row["replacement"], max_chars) is None:
                counts["new_not_short"] += 1
                continue
            example = new_example(row, max_chars)
            if example is None:
                counts["new_no_single_cited_evidence"] += 1
                continue
            encoded = encode(tokenizer, *example, max_input, max_target)
            if encoded is None:
                counts["new_token_limit"] += 1
                continue
            output.write((json.dumps(encoded, separators=(",", ":")) + "\n").encode())
            counts["new_encoded"] += 1
            counts["new_numeric_encoded"] += bool(row["numeric"])
            if index == 1 or index % 1000 == 0 or index == len(new_rows):
                print(f"V2 REFINE PREPARE {index}/{len(new_rows)} {dict(counts)}",
                      flush=True)
    counts["total_encoded"] = counts["replay_encoded"] + counts["new_encoded"]
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-train", type=Path, required=True)
    parser.add_argument("--v2-dev", type=Path, required=True)
    parser.add_argument("--full-train", type=Path, required=True)
    parser.add_argument("--warm-adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-train-edits", type=int, default=50000)
    parser.add_argument("--max-input-length", type=int, default=1024)
    parser.add_argument("--max-target-length", type=int, default=96)
    parser.add_argument("--max-span-chars", type=int, default=80)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--stop-after-steps", type=int)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--scratch-dir", type=Path, default=Path("/tmp/revproof_v2_refine"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if min(args.max_train_edits, args.max_input_length, args.max_target_length,
           args.max_span_chars, args.max_steps, args.save_steps,
           args.logging_steps) < 1:
        parser.error("limits must be positive")
    if args.stop_after_steps is not None and not 1 <= args.stop_after_steps <= args.max_steps:
        parser.error("stop-after-steps must be inside planned training")
    warm_protocol_path = args.warm_adapter.parent / "protocol.json"
    if not warm_protocol_path.is_file() or not (args.warm_adapter / "adapter_config.json").is_file():
        parser.error("V2 adapter or protocol missing")
    warm = json.loads(warm_protocol_path.read_text(encoding="utf-8"))
    if (warm.get("role") != "reference_conditioned_span_infiller_v2" or
            warm.get("train_sha256") != sha256(args.v2_train) or
            warm.get("dev_sha256") != sha256(args.v2_dev) or
            warm.get("max_input_length") != args.max_input_length or
            warm.get("max_target_length") != args.max_target_length):
        parser.error("V2 training data or token limits differ from warm adapter")
    weights = adapter_weights(args.warm_adapter)
    v2_rows = load(args.v2_train, "train")
    dev_ids = {row["id"] for row in load(args.v2_dev, "dev")}
    v2_ids = {row["id"] for row in v2_rows}
    selected = select_rows(args.full_train, args.max_train_edits)
    if any(row["id"] in dev_ids for row in selected):
        parser.error("full training data overlaps V2 development IDs")
    new_rows = [row for row in selected if row["id"] not in v2_ids]
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(warm["model"])
    encoded_path = args.scratch_dir / args.output.name / "encoded_train.jsonl"
    counts = prepare(v2_rows, new_rows, tokenizer, encoded_path,
                     args.max_input_length, args.max_target_length,
                     args.max_span_chars)
    counts["full_corpus_selected"] = len(selected)
    counts["full_corpus_overlap_v2_articles"] = len(selected) - len(new_rows)
    protocol = {"role": "v2_short_span_replay_continuation",
                "model": warm["model"],
                "v2_train_sha256": sha256(args.v2_train),
                "v2_dev_sha256": sha256(args.v2_dev),
                "full_train_sha256": sha256(args.full_train),
                "warm_protocol_sha256": sha256(warm_protocol_path),
                "warm_weights_sha256": sha256(weights),
                "new_keys_sha256": hashlib.sha256(",".join(
                    f"{r['id']}:{r['sentence_index']}" for r in new_rows).encode()).hexdigest(),
                "max_input_length": args.max_input_length,
                "max_target_length": args.max_target_length,
                "max_span_chars": args.max_span_chars,
                "max_steps": args.max_steps, "effective_batch_size": 4,
                "seed": args.seed, "counts": counts,
                "warning": "Silver exact and citations are not factual support."}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    if protocol_path.is_file() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        parser.error("output contains a different continuation experiment")
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)
    if args.prepare_only:
        return
    if counts["new_encoded"] < 1000 or counts["replay_encoded"] < 1000:
        parser.error("insufficient new or replay training examples")
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import (AutoModelForSeq2SeqLM, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainerCallback,
                              TrainingArguments, set_seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    set_seed(args.seed)
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    base = AutoModelForSeq2SeqLM.from_pretrained(warm["model"],
                                                 quantization_config=quant,
                                                 device_map="auto")
    model = PeftModel.from_pretrained(
        prepare_model_for_kbit_training(base), str(args.warm_adapter), is_trainable=True)
    model.config.use_cache = False
    model.print_trainable_parameters()
    settings = TrainingArguments(
        output_dir=str(args.scratch_dir / args.output.name / "trainer_state"),
        max_steps=args.max_steps, per_device_train_batch_size=1,
        gradient_accumulation_steps=4, learning_rate=2e-5,
        logging_steps=args.logging_steps, save_strategy="steps",
        save_steps=args.save_steps, save_total_limit=2, report_to="none",
        remove_unused_columns=False, seed=args.seed, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit")
    class StopAtStep(TrainerCallback):
        def on_step_end(self, arguments, state, control, **kwargs):
            if (args.stop_after_steps is not None and
                    state.global_step >= args.stop_after_steps):
                control.should_save = True
                control.should_training_stop = True
            return control
    trainer = Trainer(model=model, args=settings,
                      train_dataset=IndexedJsonlDataset(encoded_path),
                      data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
                      processing_class=tokenizer, callbacks=[StopAtStep()])
    if args.resume and not (args.resume / "trainer_state.json").is_file():
        parser.error("resume checkpoint lacks trainer state")
    metrics = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None).metrics
    metrics["actual_global_step"] = trainer.state.global_step
    if (args.stop_after_steps is not None and
            trainer.state.global_step != args.stop_after_steps):
        raise RuntimeError("continuation stopped at unexpected step")
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    (args.output / "train_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
