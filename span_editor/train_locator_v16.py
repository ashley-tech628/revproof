"""Train the first V16 stage: evidence-conditioned edit-span QA."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from span_editor.common import ranked, sha256
from span_editor.focused_v19 import replacement_for_window
from span_editor.locator import encode_pair, candidate_sentences, question
from span_editor.locator_v16 import (gold_span, positive_reference, training_view,
                                     wrong_evidence)
from span_editor.train_v10 import select_rows
from span_editor.v2_data import load as load_v2


def short_v10_eligible(edit):
    """Match the bounded, cited span task used by the V2 development slice."""
    span = gold_span(edit)
    if span is None:
        return False
    index = edit["sentence_index"]
    old = edit["source_sentences"][index]
    if replacement_for_window(old, edit["replacement"], span[0], span[1], 80) is None:
        return False
    return any(0 <= ref < len(edit["evidence_items"]) and
               positive_reference(edit, ref) for ref in edit["reference_ids"])


def select_training(v2_path, v10_path, v2_limit, v10_limit, short_v10=False):
    all_v2 = load_v2(v2_path, "train")
    v2 = ranked(all_v2)[:v2_limit]
    if short_v10:
        excluded = {row["id"] for row in all_v2}
        by_article = {}
        with Path(v10_path).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("source_dataset") != "FRUIT-WIKI-sentence-v10" or row.get("split") != "train":
                    raise ValueError("invalid V10 training row")
                if row["id"] in excluded or not short_v10_eligible(row):
                    continue
                key = hashlib.sha256(f"{row['id']}:{row['sentence_index']}".encode()).digest()
                if row["id"] not in by_article or key < by_article[row["id"]][0]:
                    by_article[row["id"]] = (key, row)
        if len(by_article) < min(5000, v10_limit):
            raise ValueError(f"only {len(by_article)} article-disjoint short V10 edits")
        chosen = sorted(by_article.values(), key=lambda item: (item[0], item[1]["id"]))
        return v2 + [row for _, row in chosen[:v10_limit]]
    v2_ids = {row["id"] for row in v2}
    v10 = [row for row in select_rows(v10_path, v10_limit + len(v2_ids))
           if row["id"] not in v2_ids][:v10_limit]
    return v2 + v10


def prepare(tokenizer, edits, max_length, max_refs=2):
    examples = []
    counts = Counter()
    for position, edit in enumerate(edits, 1):
        span = gold_span(edit)
        if span is None:
            counts["unusable_span"] += 1
            continue
        sentence_index = edit.get("edit_index", edit.get("sentence_index"))
        positive_count = 0
        for index in edit["reference_ids"][:max_refs]:
            if not positive_reference(edit, index):
                counts["unsupported_individual_reference"] += 1
                continue
            view = training_view(edit, index, span)
            sentence = view["source_sentences"][sentence_index]
            # Do not silently truncate the evidence title or its relevant row.
            if len(tokenizer(question(view), sentence, truncation=False).input_ids) > max_length:
                counts["over_token_limit"] += 1
                continue
            encoded = encode_pair(tokenizer, view, sentence_index, max_length, True)
            if encoded is None:
                counts["unmappable_span"] += 1
                continue
            examples.append(encoded[0])
            counts["positive"] += 1
            positive_count += 1
            # Other sentences are safe silver-target negatives only for
            # one-edit articles. The V10 multi-edit flag guards this case.
            if not edit.get("multi_edit_article", False):
                for other in candidate_sentences(view, 1)[1:]:
                    negative = encode_pair(tokenizer, view, other, max_length, True)
                    if negative is not None:
                        examples.append(negative[0])
                        counts["other_sentence_negative"] += 1
        if positive_count:
            wrong = wrong_evidence(edit)
            if wrong is not None:
                view = training_view(edit, wrong)
                view["edit_index"] = -1
                sentence = view["source_sentences"][sentence_index]
                if len(tokenizer(question(view), sentence, truncation=False).input_ids) <= max_length:
                    negative = encode_pair(tokenizer, view, sentence_index,
                                           max_length, True)
                    if negative is not None:
                        examples.append(negative[0])
                        counts["wrong_evidence_negative"] += 1
        if position == 1 or position % 1000 == 0 or position == len(edits):
            print(f"V16 ENCODE {position}/{len(edits)} {dict(counts)}", flush=True)
    return examples, dict(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v2-train", type=Path, required=True)
    ap.add_argument("--v2-dev", type=Path, required=True)
    ap.add_argument("--v10-train", type=Path, required=True)
    ap.add_argument("--v10-dev", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", default="FacebookAI/roberta-base")
    ap.add_argument("--max-v2-rows", type=int, default=2000)
    ap.add_argument("--max-v10-edits", type=int, default=2000)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--max-steps", type=int,
                    help="Optional steps, must cover at least one pass of the selected examples")
    ap.add_argument("--logging-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--short-v10", action="store_true",
                    help="sample bounded cited V10 spans from distinct articles outside V2 training")
    args = ap.parse_args()
    if min(args.max_v2_rows, args.max_v10_edits, args.max_length,
           args.logging_steps) < 1 or (args.max_steps is not None and args.max_steps < 1):
        ap.error("limits must be positive")
    if args.max_length < 128:
        ap.error("max-length must be at least 128")
    if not all(path.is_file() for path in (args.v2_train, args.v2_dev,
                                          args.v10_train, args.v10_dev)):
        ap.error("missing V2 or V10 converted data")
    edits = select_training(args.v2_train, args.v10_train,
                            args.max_v2_rows, args.max_v10_edits,
                            short_v10=args.short_v10)
    train_ids = {row["id"] for row in edits}
    dev_ids = {row["id"] for row in load_v2(args.v2_dev, "dev")}
    with args.v10_dev.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("split") != "dev":
                ap.error("V10 dev contains a non-development row")
            dev_ids.add(row["id"])
    if train_ids & dev_ids:
        ap.error("training and development article IDs overlap")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast or tokenizer.cls_token_id is None:
        ap.error("model needs a fast tokenizer with a CLS token")
    examples, counts = prepare(tokenizer, edits, args.max_length)
    if counts.get("positive", 0) < 100:
        ap.error("fewer than 100 positive examples after audit")
    one_pass_steps = math.ceil(len(examples) / 16)
    if args.max_steps is not None and args.max_steps < one_pass_steps:
        ap.error(f"max-steps {args.max_steps} does not cover one pass ({one_pass_steps})")
    steps = args.max_steps or one_pass_steps
    protocol = {"role": ("matched_short_evidence_span_locator_v25" if args.short_v10
                         else "expanded_evidence_span_locator_v16_pilot"),
                "model": args.model,
                "v2_dev_sha256": sha256(args.v2_dev),
                "input_hashes": {str(path): sha256(path) for path in
                                 (args.v2_train, args.v2_dev,
                                  args.v10_train, args.v10_dev)},
                "selected_edits": len(edits), "selected_articles": len(train_ids),
                "max_length": args.max_length, "max_steps": steps,
                "one_pass_steps": one_pass_steps,
                "seed": args.seed, "counts": counts,
                "warning": "Wrong-evidence negatives are silver-target labels, not universal factual negatives."}
    if args.short_v10:
        protocol["short_v10"] = True
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        ap.error("output directory has a different protocol")
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)
    if args.prepare_only:
        return
    import torch
    from transformers import (AutoModelForQuestionAnswering, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    set_seed(args.seed)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model)
    settings = TrainingArguments(
        output_dir=str(args.output / "trainer_state"),
        max_steps=steps, per_device_train_batch_size=8,
        gradient_accumulation_steps=2, learning_rate=3e-5,
        warmup_ratio=0.06, weight_decay=0.01,
        logging_steps=args.logging_steps, save_strategy="no",
        report_to="none", remove_unused_columns=False, seed=args.seed,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported())
    trainer = Trainer(model=model, args=settings, train_dataset=examples,
                      data_collator=DataCollatorWithPadding(tokenizer),
                      processing_class=tokenizer)
    print(f"V16 TRAIN: {len(examples)} examples, {steps} steps", flush=True)
    metrics = trainer.train().metrics
    trainer.save_model(str(args.output / "model"))
    tokenizer.save_pretrained(str(args.output / "model"))
    (args.output / "train_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
