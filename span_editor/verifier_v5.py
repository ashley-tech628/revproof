"""Evidence/claim cross-encoder with explicit counterfactual table negatives.

The labels are silver and synthetic. A high score is not proof of factual
support; deployment requires a separately audited calibration set.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from span_editor.common import ranked, sha256, write_json
from span_editor.v4_data import load
from span_editor.v4_plan import changed_new_fragment, table_fields, validate_edit


_WORD = re.compile(r"\w+", re.UNICODE)
_BAD_VALUE = re.compile(r"https?://|\[|\]|[\n\r]")


def table_view(evidence, fields=None):
    fields = table_fields(evidence) if fields is None else fields
    if not fields:
        return evidence
    title = evidence.split("[HEADER]", 1)[0].strip()
    return title + "\n" + "\n".join(f"{key}: {value}" for key, value in fields)


def input_pair(old, new, evidence):
    change = changed_new_fragment(old, new)
    return (f"Old: {old}\nProposed: {new}\nChanged words: {change}",
            table_view(evidence))


def counterfactuals(old, new, evidence):
    """Create hard negatives only where a table value is explicit in the edit."""
    fields = table_fields(evidence)
    if len(fields) < 2:
        return []
    candidates = []
    for index, (header, value) in enumerate(fields):
        value = value.strip()
        if (len(value) < 3 or len(value) > 70 or _BAD_VALUE.search(value) or
                value.casefold() in old.casefold() or
                new.casefold().count(value.casefold()) != 1):
            continue
        for other_index, (other_header, other_value) in enumerate(fields):
            other_value = other_value.strip()
            if (other_index == index or len(other_value) < 3 or
                    len(other_value) > 70 or _BAD_VALUE.search(other_value) or
                    not any(ch.isalpha() for ch in other_value) or
                    other_value.casefold() in new.casefold() or
                    other_value.casefold() == value.casefold()):
                continue
            # Prefer comparable columns such as '2020 Club' and '2021 Club'.
            overlap = len(set(_WORD.findall(header.casefold())) &
                          set(_WORD.findall(other_header.casefold())))
            candidates.append((-overlap, -len(value), index, other_index))
    if not candidates:
        return []
    _, _, index, other_index = min(candidates)
    value = fields[index][1].strip()
    wrong = fields[other_index][1].strip()
    match = re.search(re.escape(value), new, re.IGNORECASE)
    if match is None:
        return []
    wrong_sentence = new[:match.start()] + wrong + new[match.end():]
    swapped = fields.copy()
    swapped[index] = (fields[index][0], fields[other_index][1])
    swapped[other_index] = (fields[other_index][0], fields[index][1])
    return [(wrong_sentence, table_view(evidence), "wrong_column_value"),
            (new, table_view(evidence, swapped), "swapped_table_columns")]


def training_records(rows):
    """Return positive silver edits and controlled false alternatives."""
    records = []
    counts = Counter()
    for row in rows:
        old, new = row["old"], row["replacement"]
        for evidence_id in row["reference_ids"][:1]:
            evidence = row["evidence_items"][evidence_id]
            if old == new or validate_edit(old, new, evidence):
                counts["skipped_uncheckable_positive"] += 1
                continue
            first, second = input_pair(old, new, evidence)
            records.append((first, second, 1, row["id"], "silver_reference"))
            counts["positive"] += 1
            for proposed, view, kind in counterfactuals(old, new, evidence):
                changed = changed_new_fragment(old, proposed)
                first = f"Old: {old}\nProposed: {proposed}\nChanged words: {changed}"
                records.append((first, view, 0, row["id"], kind))
                counts[kind] += 1
    return records, dict(counts)


def encode_records(tokenizer, records, max_length):
    encoded = []
    for first, second, label, _, _ in records:
        item = tokenizer(first, second, truncation=True, max_length=max_length)
        item["labels"] = label
        encoded.append(item)
    return encoded


def score_pairs(model, tokenizer, pairs, batch_size=12, max_length=512):
    import torch
    if not pairs:
        return []
    device = next(model.parameters()).device
    model.eval()
    scores = []
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        tokens = tokenizer([x[0] for x in batch], [x[1] for x in batch],
                           padding=True, truncation=True, max_length=max_length,
                           return_tensors="pt")
        tokens = {key: value.to(device) for key, value in tokens.items()}
        with torch.inference_mode():
            probs = torch.softmax(model(**tokens).logits.float(), dim=-1)[:, 1]
        scores.extend(probs.cpu().tolist())
    return scores


def train(args):
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments,
                              set_seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for verifier training")
    if min(args.max_train_rows, args.max_steps, args.max_length) < 1:
        raise ValueError("training limits must be positive")
    rows = ranked(load(args.train, "train"))[:args.max_train_rows]
    dev = load(args.dev, "dev")
    if {row["id"] for row in rows} & {row["id"] for row in dev}:
        raise ValueError("train/dev overlap")
    records, counts = training_records(rows)
    if counts.get("positive", 0) < 100 or counts.get("wrong_column_value", 0) < 100:
        raise ValueError(f"too few controlled table examples: {counts}")
    # Hold out complete train IDs for a synthetic-label sanity check.
    fit = [record for record in records if record[3] % 10 != 0]
    held = [record for record in records if record[3] % 10 == 0]
    if not held or not fit:
        raise ValueError("empty verifier fit or held-out train split")
    protocol = {"role": "silver_counterfactual_table_verifier_v5",
                "train_sha256": sha256(args.train), "dev_sha256": sha256(args.dev),
                "verifier_code_sha256": sha256(__file__),
                "plan_code_sha256": sha256(Path(__file__).with_name("v4_plan.py")),
                "model": args.model, "max_train_rows": args.max_train_rows,
                "max_steps": args.max_steps, "max_length": args.max_length,
                "seed": args.seed, "counts": counts,
                "warning": "Silver and synthetic labels do not establish factual support."}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("output has a different verifier protocol")
    write_json(protocol_path, protocol)
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    encoded = encode_records(tokenizer, fit, args.max_length)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    settings = TrainingArguments(
        output_dir=str(args.output / "trainer_state"), max_steps=args.max_steps,
        per_device_train_batch_size=8, gradient_accumulation_steps=2,
        learning_rate=2e-5, warmup_ratio=0.05, weight_decay=0.01,
        logging_steps=50, save_strategy="no", report_to="none",
        remove_unused_columns=False, seed=args.seed,
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported())
    trainer = Trainer(model=model, args=settings, train_dataset=encoded,
                      data_collator=DataCollatorWithPadding(tokenizer),
                      processing_class=tokenizer)
    print(f"VERIFIER V5: fit={len(fit)}, held={len(held)}, counts={counts}", flush=True)
    metrics = trainer.train().metrics
    trainer.save_model(str(args.output / "model"))
    tokenizer.save_pretrained(str(args.output / "model"))
    held_scores = score_pairs(model, tokenizer, [(r[0], r[1]) for r in held],
                              max_length=args.max_length)
    confusion = Counter((label, score >= 0.8) for label, score in
                        zip((r[2] for r in held), held_scores))
    report = {"train_metrics": metrics, "held_train_ids": len({r[3] for r in held}),
              "held_synthetic_labels": {f"label_{label}_accepted_{accepted}": n
                                        for (label, accepted), n in confusion.items()},
              "threshold_diagnostic": 0.8,
              "warning": "Synthetic holdout is a sanity check, not a factual-support benchmark."}
    write_json(args.output / "train_summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


def prepare(args):
    rows = ranked(load(args.train, "train"))[:args.max_train_rows]
    dev = load(args.dev, "dev")
    if {row["id"] for row in rows} & {row["id"] for row in dev}:
        raise ValueError("train/dev overlap")
    records, counts = training_records(rows)
    print(json.dumps({"selected_train_rows": len(rows), "examples": len(records),
                      "counts": counts, "train_sha256": sha256(args.train),
                      "dev_sha256": sha256(args.dev)}, indent=2), flush=True)


def candidate_old(plan):
    new = plan["new_sentence"]
    start = plan["start"]
    return new[:start] + plan["old_span"] + new[start + len(plan["new_span"]):]


def select_candidate(candidates, probabilities, threshold):
    eligible = [(probability, -index, candidate) for index, (candidate, probability)
                in enumerate(zip(candidates, probabilities))
                if candidate["plan"] and not candidate["rechecks"] and
                probability >= threshold]
    return max(eligible, default=(None, None, None))[2]


def diagnose(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    protocol = json.loads((args.model_dir.parent / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("role") != "silver_counterfactual_table_verifier_v5":
        raise ValueError("wrong verifier protocol")
    if (protocol["verifier_code_sha256"] != sha256(__file__) or
            protocol["plan_code_sha256"] != sha256(Path(__file__).with_name("v4_plan.py"))):
        raise ValueError("verifier code differs from trained protocol")
    summary = json.loads((args.predictions.parent / "summary.json").read_text(encoding="utf-8"))
    if summary["dev_sha256"] != protocol["dev_sha256"]:
        raise ValueError("predictions and verifier development data differ")
    if not summary["role"].startswith("seen_dev_v4_"):
        raise ValueError("first diagnostic requires already inspected development predictions")
    rows = [json.loads(line) for line in args.predictions.open(encoding="utf-8") if line.strip()]
    model = AutoModelForSequenceClassification.from_pretrained(str(args.model_dir)).to(
        "cuda" if torch.cuda.is_available() else "cpu").eval()
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), use_fast=True)
    counts = Counter()
    audit = []
    for n, row in enumerate(rows, 1):
        pairs = []
        candidates = []
        for candidate in row["candidates"]:
            plan = candidate["plan"]
            if not plan:
                candidates.append({**candidate, "rechecks": candidate["checks"]})
                pairs.append(("", ""))
                continue
            old = candidate_old(plan)
            checks = validate_edit(old, plan["new_sentence"], plan["evidence"])
            candidates.append({**candidate, "rechecks": checks})
            pairs.append(input_pair(old, plan["new_sentence"], plan["evidence"]))
        probabilities = score_pairs(model, tokenizer, pairs, max_length=protocol["max_length"])
        selected = select_candidate(candidates, probabilities, args.threshold)
        plan = selected["plan"] if selected else None
        exact = bool(plan and plan["sentence_index"] == row["gold_sentence_index"]
                     and plan["new_sentence"] == row["gold_replacement"])
        counts["v5_changed"] += plan is not None
        counts["v5_silver_exact"] += exact
        counts["v4_changed"] += row["v4_verified"]["scores"]["changed"]
        counts["v4_silver_exact"] += row["v4_verified"]["scores"]["full_exact"]
        counts["numeric_n"] += bool(row["gold_new_numbers"])
        counts["v5_numeric_exact"] += exact and bool(row["gold_new_numbers"])
        audit.append({"id": row["id"], "gold_sentence_index": row["gold_sentence_index"],
                      "gold_replacement": row["gold_replacement"],
                      "selected_pair": selected["pair"] if selected else None,
                      "selected_answer": selected["answer"] if selected else None,
                      "selected_silver_exact": exact,
                      "candidates": [{"pair": c["pair"], "answer": c["answer"],
                                      "mechanical_checks": c["rechecks"],
                                      "verifier_probability": round(prob, 6)}
                                     for c, prob in zip(candidates, probabilities)]})
        if n == 1 or n % 10 == 0 or n == len(rows):
            print(f"VERIFIER V5 DIAGNOSE: {n}/{len(rows)}", flush=True)
    report = {"role": "seen_v5_verifier_diagnostic", "n": len(rows),
              "threshold": args.threshold, "predictions_sha256": sha256(args.predictions),
              "verifier_protocol_sha256": sha256(args.model_dir.parent / "protocol.json"),
              "counts": dict(counts), "rows": audit,
              "warning": "Seen silver exact is not a fresh score; probabilities require factual blind audit."}
    write_json(args.output, report)
    print(json.dumps({key: report[key] for key in ("role", "n", "threshold", "counts")},
                     indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--train", type=Path, required=True)
    fit.add_argument("--dev", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--model", default="FacebookAI/roberta-base")
    fit.add_argument("--max-train-rows", type=int, default=12000)
    fit.add_argument("--max-steps", type=int, default=600)
    fit.add_argument("--max-length", type=int, default=512)
    fit.add_argument("--seed", type=int, default=42)
    preview = sub.add_parser("prepare")
    preview.add_argument("--train", type=Path, required=True)
    preview.add_argument("--dev", type=Path, required=True)
    preview.add_argument("--max-train-rows", type=int, default=12000)
    check = sub.add_parser("diagnose")
    check.add_argument("--predictions", type=Path, required=True)
    check.add_argument("--model-dir", type=Path, required=True)
    check.add_argument("--threshold", type=float, default=0.8)
    check.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    elif args.command == "prepare":
        prepare(args)
    else:
        if not 0 <= args.threshold <= 1:
            parser.error("threshold must be between 0 and 1")
        diagnose(args)


if __name__ == "__main__":
    main()
