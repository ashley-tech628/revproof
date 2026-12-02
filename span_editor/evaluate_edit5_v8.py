"""Diagnose full-article EDIT5 on previously inspected FRUIT development IDs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from fruit_data import normalize_fruit
from span_editor.common import write_json
from span_editor.edit5_v8 import NUMBER, parse_edit5
from span_editor.evaluate import edit_content_f1, generate
from span_editor.train_edit5_v8 import digest, jsonl


def scores(row, full, corrected_gold):
    return {"full_exact": full == corrected_gold,
            "legacy_full_exact": full == row["gold"],
            "changed": full != row["source"],
            "edit_content_f1": edit_content_f1(row["source"], full, corrected_gold)}


def summarize(rows, name):
    values = [item[name]["scores"] for item in rows]
    return {"n": len(values), "full_exact": sum(value["full_exact"] for value in values),
            "legacy_full_exact": sum(value["legacy_full_exact"] for value in values),
            "changed": sum(value["changed"] for value in values),
            "mean_edit_content_f1": sum(value["edit_content_f1"] for value in values) / len(values)
            if values else 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--seen-predictions", type=Path, required=True,
                        help="Existing v4 seen20 predictions; fixes the previously inspected IDs")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=20)
    args = parser.parse_args()
    if args.max_rows < 1 or args.data.name != "dev_00009.jsonl":
        parser.error("requires a positive row count and official converted FRUIT dev shard")
    protocol_file = args.adapter.parent / "protocol.json"
    if not protocol_file.is_file() or not (args.adapter / "adapter_config.json").is_file():
        parser.error("missing trained EDIT5 v8 adapter/protocol")
    training = json.loads(protocol_file.read_text(encoding="utf-8"))
    if (training.get("role") != "fruit_full_article_edit5_v8" or
            training["dev_sha256"] != digest(args.data) or
            training["code_sha256"] != digest(Path(__file__).with_name("edit5_v8.py"))):
        parser.error("training, data or parser version mismatch")
    prior = [item for item in jsonl(args.seen_predictions)][:args.max_rows]
    if not prior or len({item["id"] for item in prior}) != len(prior):
        parser.error("invalid seen ID list")
    wanted = {p["id"] for p in prior}
    by_id = {row["id"]: row for row in jsonl(args.data) if row["id"] in wanted}
    if len(by_id) != len(prior):
        parser.error("seen IDs missing from official development shard")
    for row in by_id.values():
        source, gold = normalize_fruit(row["input"], row["target"])
        if source != row["source"] or gold != row["gold"]:
            parser.error("development row does not match stored reconstruction")
    protocol = {"role": "seen_dev_edit5_v8_diagnostic", "ids": [p["id"] for p in prior],
                "data_sha256": digest(args.data),
                "seen_predictions_sha256": digest(args.seen_predictions),
                "training_protocol_sha256": digest(protocol_file),
                "warning": "Previously inspected silver rows; factual support needs human audit."}
    output_protocol = args.output / "evaluation_protocol.json"
    if output_protocol.is_file() and json.loads(output_protocol.read_text(encoding="utf-8")) != protocol:
        parser.error("existing output has a different evaluation protocol")
    write_json(output_protocol, protocol)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    tokenizer = AutoTokenizer.from_pretrained(training["model"])
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    base = AutoModelForSeq2SeqLM.from_pretrained(training["model"],
                                                 quantization_config=quant, device_map="auto")
    editor = PeftModel.from_pretrained(base, str(args.adapter)).eval()
    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    results = []
    for index, item in enumerate(prior):
        row = by_id[item["id"]]
        path = completed / f"{index:04d}.json"
        if path.is_file():
            result = json.loads(path.read_text(encoding="utf-8"))
            if result["id"] != row["id"]:
                raise ValueError("completed row ID mismatch")
        else:
            corrected_gold, gold_audit = parse_edit5(
                row["input"], row["target"], check_numbers=False,
                require_reference=False)
            if corrected_gold is None:
                corrected_gold = row["gold"]
            answer = generate(editor, tokenizer, row["input"], training["max_input_length"],
                              training["max_target_length"], torch)
            raw, raw_audit = parse_edit5(
                row["input"], answer or "", check_numbers=False,
                require_reference=False) if answer is not None else (
                    None, {"reason": "input_over_token_limit"})
            raw = raw if raw is not None else row["source"]
            verified, audit = parse_edit5(row["input"], answer or "") if answer is not None else (
                None, {"reason": "input_over_token_limit", "edits": []})
            verified = verified if verified is not None else row["source"]
            numeric = bool(Counter(NUMBER.findall(corrected_gold)) -
                           Counter(NUMBER.findall(row["source"])))
            result = {"id": row["id"], "source": row["source"],
                      "gold": corrected_gold, "legacy_gold": row["gold"],
                      "gold_render_issue": gold_audit["reason"],
                      "input": row["input"], "gold_target": row["target"],
                      "answer": answer, "audit": audit, "raw_audit": raw_audit,
                      "numeric": numeric,
                      "raw": {"full": raw, "scores": scores(row, raw, corrected_gold)},
                      "verified": {"full": verified,
                                   "scores": scores(row, verified, corrected_gold)},
                      "v4_archived": {"full": item["v4_verified"]["full"],
                                      "scores": scores(row, item["v4_verified"]["full"],
                                                       corrected_gold)}}
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temporary.replace(path)
        results.append(result)
        print(f"EDIT5 V8: {index + 1}/{len(prior)}, raw_exact={result['raw']['scores']['full_exact']}, "
              f"verified={result['audit']['reason'] is None}", flush=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    report = {"role": protocol["role"], "n": len(results),
              "conditions": {name: summarize(results, name) for name in
                             ("v4_archived", "raw", "verified")},
              "legacy_gold_differs": sum(result["gold"] != result["legacy_gold"]
                                         for result in results),
              "gold_render_issues": dict(Counter(result["gold_render_issue"]
                                                for result in results if result["gold_render_issue"])),
              "valid_plans": sum(result["audit"]["reason"] is None for result in results),
              "rejections": dict(Counter(result["audit"]["reason"] for result in results
                                         if result["audit"]["reason"] is not None)),
              "numeric": {"n": sum(result["numeric"] for result in results),
                          "verified_exact": sum(result["numeric"] and
                                                result["verified"]["scores"]["full_exact"]
                                                for result in results)},
              "warning": protocol["warning"]}
    write_json(args.output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
