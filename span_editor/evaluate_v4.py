"""Evaluate a cross-fit-trained sentence editor on frozen FRUIT development IDs."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from evaluate_fruit_gate import lcs_f1
from fruit_local import collapse
from span_editor.common import sha256, write_json
from span_editor.evaluate import edit_content_f1, generate
from span_editor.train_selector import rank_pairs
from span_editor.v4_data import load
from span_editor.v4_plan import (apply_plan, build_plan, edit_prompt,
                                 parse_answer, prompt, validate_edit)


def inference_view(row):
    return {key: row[key] for key in
            ("id", "source", "source_sentences", "evidence", "evidence_items")}


def oracle_pair(row):
    if not row["reference_ids"]:
        return []
    return [{"sentence_index": row["edit_index"],
             "evidence_id": row["reference_ids"][0],
             "selector_probability": 1.0}]


def updater_protocol_path(adapter):
    for path in (adapter.parent / "protocol.json",
                 adapter.parent.parent / "protocol.json"):
        if path.is_file():
            return path
    raise ValueError("missing updater protocol beside adapter or checkpoint run")


def select_ids(ids_file, by_id, seen_diagnostic=False, max_rows=None):
    record = json.loads(ids_file.read_text(encoding="utf-8"))
    ids = record["ids"]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("invalid development ID list")
    if seen_diagnostic:
        if record.get("role") != "held_out_silver_span_edit":
            raise ValueError("seen diagnostic requires the previously inspected v1 IDs")
        ids = [identifier for identifier in ids if identifier in by_id]
        if max_rows is not None:
            ids = ids[:max_rows]
        if not ids:
            raise ValueError("no inspected IDs in v4 development data")
        return ids
    if record.get("role") != "future_development_slice_not_yet_evaluated":
        raise ValueError("invalid frozen development ID file")
    if any(identifier not in by_id for identifier in ids):
        raise ValueError("frozen ID missing from v4 development data")
    return ids


def prediction(gold, plan):
    full = collapse(apply_plan(gold, plan))
    index = plan["sentence_index"] if plan else None
    replacement = plan["new_sentence"] if plan else gold["old"]
    scores = {"full_exact": full == gold["gold"],
              "changed": full != gold["source"],
              "correct_sentence": index == gold["edit_index"],
              "replacement_exact": index == gold["edit_index"] and
              replacement == gold["replacement"],
              "edit_content_f1": edit_content_f1(gold["source"], full,
                                                 gold["gold"]),
              "replacement_lcs_f1": lcs_f1(replacement, gold["replacement"])
              if index is None or index == gold["edit_index"] else 0.0}
    return {"plan": plan, "full": full, "scores": scores}


def summarize(rows, condition):
    values = [row[condition]["scores"] for row in rows]
    return {"n": len(values),
            "full_exact": sum(x["full_exact"] for x in values),
            "changed": sum(x["changed"] for x in values),
            "correct_sentence": sum(x["correct_sentence"] for x in values),
            "mean_edit_content_f1": sum(x["edit_content_f1"] for x in values) / len(values)}


def split_summary(rows, condition):
    groups = {"numeric": [], "nonnumeric": []}
    for row in rows:
        groups["numeric" if row["gold_new_numbers"] else "nonnumeric"].append(row)
    return {name: summarize(group, condition) if group else {"n": 0}
            for name, group in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--selector-run", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-rows", type=int, default=40)
    parser.add_argument("--seen-diagnostic", action="store_true")
    parser.add_argument("--oracle-reference", action="store_true")
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()
    if args.audit_rows < 1 or (args.max_rows is not None and args.max_rows < 1):
        parser.error("row limits must be positive")
    if args.max_rows is not None and not args.seen_diagnostic:
        parser.error("--max-rows is only for inspected development diagnostics")
    if args.oracle_reference and not args.seen_diagnostic:
        parser.error("oracle evidence is only allowed in inspected development diagnostics")
    selector_protocol_file = args.selector_run / "protocol.json"
    try:
        updater_protocol_file = updater_protocol_path(args.adapter)
    except ValueError as error:
        parser.error(str(error))
    if not (args.selector_run / "full" / "model" / "config.json").is_file():
        parser.error("missing trained full selector")
    if not (args.adapter / "adapter_config.json").is_file():
        parser.error("missing updater adapter")
    if not selector_protocol_file.is_file() or not updater_protocol_file.is_file():
        parser.error("missing training protocols")
    selector_protocol = json.loads(selector_protocol_file.read_text(encoding="utf-8"))
    updater_protocol = json.loads(updater_protocol_file.read_text(encoding="utf-8"))
    if (selector_protocol.get("role") != "crossfit_sentence_evidence_selector_v4" or
            updater_protocol.get("role") != "crossfit_evidence_sentence_updater_v4" or
            selector_protocol["train_sha256"] != updater_protocol["train_sha256"] or
            selector_protocol["dev_sha256"] != sha256(args.data) or
            updater_protocol["dev_sha256"] != sha256(args.data) or
            updater_protocol["selector_protocol_sha256"] != sha256(selector_protocol_file)):
        parser.error("training and evaluation data/protocol mismatch")
    by_id = {row["id"]: row for row in load(args.data, "dev")}
    try:
        ids = select_ids(args.ids_file, by_id, args.seen_diagnostic,
                         args.max_rows)
    except ValueError as error:
        parser.error(str(error))
    rows = [by_id[i] for i in ids]
    protocol = {"role": ("seen_dev_v4_oracle_reference_diagnostic" if args.oracle_reference
                         else "seen_dev_v4_checkpoint_diagnostic" if args.seen_diagnostic
                         else "frozen_silver_v4_sentence_edit"),
                "ids_file_sha256": sha256(args.ids_file), "ids": ids,
                "dev_sha256": sha256(args.data),
                "selector_protocol_sha256": sha256(selector_protocol_file),
                "updater_protocol_sha256": sha256(updater_protocol_file),
                "adapter": str(args.adapter), "audit_rows": args.audit_rows,
                "seen_diagnostic": args.seen_diagnostic}
    if args.oracle_reference:
        protocol["oracle_reference"] = True
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "evaluation_protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        parser.error("existing evaluation uses a different protocol")
    write_json(path, protocol)
    completed_dir = args.output / "completed_rows"
    completed_dir.mkdir(exist_ok=True)

    import torch
    from peft import PeftModel
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer,
                              BitsAndBytesConfig)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    selector_path = args.selector_run / "full" / "model"
    selector = selector_tokenizer = None
    if not args.oracle_reference:
        selector_tokenizer = AutoTokenizer.from_pretrained(str(selector_path), use_fast=True)
        from transformers import AutoModelForSequenceClassification
        selector = AutoModelForSequenceClassification.from_pretrained(
            str(selector_path)).to("cuda").eval()
    tokenizer = AutoTokenizer.from_pretrained(updater_protocol["model"])
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    base = AutoModelForSeq2SeqLM.from_pretrained(
        updater_protocol["model"], quantization_config=quant, device_map="auto")
    editor = PeftModel.from_pretrained(base, str(args.adapter)).eval()
    predictions = []
    for n, gold in enumerate(rows, 1):
        file = completed_dir / f"{n - 1:04d}.json"
        if file.is_file():
            result = json.loads(file.read_text(encoding="utf-8"))
            if result["id"] != gold["id"] or result["source"] != gold["source"]:
                parser.error("completed row does not match frozen row")
            predictions.append(result)
            continue
        source = inference_view(gold)
        pairs = (oracle_pair(gold) if args.oracle_reference else
                 rank_pairs(selector, selector_tokenizer, source, torch,
                            selector_protocol["top_sentences"],
                            selector_protocol["top_pairs"],
                            selector_protocol["max_length"]))
        candidates = []
        for pair in pairs:
            sentence_index = pair["sentence_index"]
            evidence_id = pair["evidence_id"]
            generation_prompt = (edit_prompt(source, sentence_index, evidence_id)
                                 if updater_protocol.get("mode") == "edit_only_v1"
                                 else prompt(source, sentence_index, evidence_id))
            answer = generate(editor, tokenizer,
                              generation_prompt,
                              updater_protocol["max_input_length"],
                              updater_protocol["max_target_length"], torch)
            sentence, format_checks = parse_answer(answer or "")
            checks = format_checks or (validate_edit(
                source["source_sentences"][sentence_index], sentence,
                source["evidence_items"][evidence_id]) if sentence else [])
            plan = (build_plan(source, sentence_index, evidence_id, sentence, checks)
                    if sentence else None)
            candidates.append({"pair": pair, "answer": answer,
                               "plan": plan, "checks": checks})
        unverified = next((c["plan"] for c in candidates if c["plan"]), None)
        verified = next((c["plan"] for c in candidates
                         if c["plan"] and not c["checks"]), None)
        result = {"id": gold["id"], "source": gold["source"],
                  "gold_full": gold["gold"], "gold_replacement": gold["replacement"],
                  "gold_sentence_index": gold["edit_index"],
                  "gold_new_numbers": gold["new_numbers"],
                  "ranked_pairs": pairs, "candidates": candidates,
                  "v4_unverified": prediction(gold, unverified),
                  "v4_verified": prediction(gold, verified)}
        temporary = file.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        temporary.replace(file)
        predictions.append(result)
        print(f"V4 EVALUATE: {n}/{len(rows)}, proposals={len(candidates)}, "
              f"unverified={unverified is not None}, verified={verified is not None}",
              flush=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"role": protocol["role"], "n": len(predictions),
              "ids_file_sha256": protocol["ids_file_sha256"],
              "dev_sha256": protocol["dev_sha256"],
              "conditions": {name: summarize(predictions, name)
                             for name in ("v4_unverified", "v4_verified")},
              "subgroups": {name: split_summary(predictions, name)
                            for name in ("v4_unverified", "v4_verified")},
              "diagnostics": {
                  "gold_sentence_in_pairs": sum(any(
                      p["sentence_index"] == r["gold_sentence_index"]
                      for p in r["ranked_pairs"]) for r in predictions),
                  "candidate_rejection_reasons": dict(Counter(
                      check for r in predictions for c in r["candidates"]
                      for check in c["checks"]))},
              "warning": "Silver exact and mechanical evidence checks do not establish factual support; audit predictions."}
    write_json(args.output / "summary.json", report)
    audit = sorted(predictions, key=lambda r: hashlib.sha256(
        str(r["id"]).encode()).digest())[:args.audit_rows]
    with (args.output / "audit_unfilled.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "id", "source", "selected_evidence", "proposed_edit",
            "verified_edit", "verified_checks", "factual_support",
            "removes_old_fact", "preserves_other_facts", "useful_partial",
            "notes"])
        writer.writeheader()
        for row in audit:
            raw = row["v4_unverified"]["plan"]
            verified = row["v4_verified"]["plan"]
            writer.writerow({"id": row["id"], "source": row["source"],
                             "selected_evidence": raw["evidence"] if raw else "",
                             "proposed_edit": row["v4_unverified"]["full"],
                             "verified_edit": row["v4_verified"]["full"],
                             "verified_checks": ",".join(raw["checks"]) if raw else ""})
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
