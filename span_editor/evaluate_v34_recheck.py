"""Small paired inference-time recheck of saved V26 Qwen edits.

The recheck sees only deployment fields, the saved first-pass location and
phrase, and its associated evidence. Gold is used after generation for metrics.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate import make_prediction
from span_editor.evaluate_generator_v26 import checked_adapter, checkpoint_file
from span_editor.evaluate_v2 import inference_view
from span_editor.focused_v17 import parse_answer, prompt_messages
from span_editor.validate_locator_v25 import select_frozen_rows


LOCATION_KEYS = ("sentence_index", "start", "end", "evidence_id")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def recheck_messages(source, location, first_phrase):
    messages = prompt_messages(source, *(location[k] for k in LOCATION_KEYS))
    messages[-1]["content"] += (
        "\nFirst-pass replacement: " + json.dumps(first_phrase, ensure_ascii=False) +
        "\nCheck the first pass against the newer evidence. Correct wrong or "
        "missing names, numbers, roles, dates, and qualifiers. Keep the same "
        "marked span and return only {\"replacement\":\"short text\"}, or "
        "{\"replacement\":null} if the evidence does not justify an edit."
    )
    return messages


def generate_recheck(model, tokenizer, source, location, first_phrase,
                     max_input, max_target, torch):
    messages = recheck_messages(source, location, first_phrase)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    ids = tokenizer(prompt, add_special_tokens=False).input_ids
    if len(ids) > max_input:
        return {"phrase": None, "raw": None, "input_tokens": len(ids)}, "input_too_long"
    batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    batch = {key: value.to(model.device) for key, value in batch.items()}
    with torch.inference_mode():
        output = model.generate(**batch, max_new_tokens=max_target,
                                do_sample=False, pad_token_id=tokenizer.pad_token_id)
    raw = tokenizer.decode(output[0, batch["input_ids"].shape[1]:],
                           skip_special_tokens=True).strip()
    old = source["source_sentences"][location["sentence_index"]]
    old_span = old[location["start"]:location["end"]]
    phrase, status = parse_answer(raw, old_span)
    return {"phrase": phrase, "raw": raw, "input_tokens": len(ids)}, status


def row_result(row, baseline, model, tokenizer, protocol, torch):
    source = inference_view(row)
    location = baseline.get("selected_candidate")
    first = baseline["predicted"].get("phrase")
    if not location or not isinstance(first, str) or not first:
        return {"id": row["id"], "status": "missing_first_pass",
                "location": location, "first_phrase": first,
                "answer": None, "baseline_full": baseline["predicted"]["full"],
                "recheck_full": row["source"], "baseline_exact":
                baseline["predicted"]["full"] == row["gold"],
                "recheck_exact": False, "baseline_edit_f1":
                baseline["predicted"]["scores"]["edit_content_f1"],
                "recheck_edit_f1": 0.0}
    answer, status = generate_recheck(
        model, tokenizer, source, location, first,
        protocol["max_input_tokens"], protocol["max_target_tokens"], torch)
    prediction = (make_prediction(row, location["sentence_index"],
                  location["start"], location["end"], answer["phrase"], 80)
                  if answer["phrase"] else None)
    return {"id": row["id"], "status": status,
            "location": {k: location[k] for k in LOCATION_KEYS},
            "first_phrase": first, "answer": answer,
            "baseline_full": baseline["predicted"]["full"],
            "recheck_full": prediction["full"] if prediction else row["source"],
            "baseline_exact": baseline["predicted"]["full"] == row["gold"],
            "recheck_exact": bool(prediction and prediction["full"] == row["gold"]),
            "baseline_edit_f1": baseline["predicted"]["scores"]["edit_content_f1"],
            "recheck_edit_f1": prediction["scores"]["edit_content_f1"] if prediction else 0.0}


def summarize(saved, start):
    n = len(saved)
    return {"role": "v34_frozen_first_pass_recheck_pilot",
            "frozen_rows_1_based": [start + 1, start + n], "n": n,
            "baseline_exact": sum(x["baseline_exact"] for x in saved),
            "recheck_exact": sum(x["recheck_exact"] for x in saved),
            "paired_gains": sum(x["recheck_exact"] and not x["baseline_exact"] for x in saved),
            "paired_losses": sum(x["baseline_exact"] and not x["recheck_exact"] for x in saved),
            "union_exact": sum(x["recheck_exact"] or x["baseline_exact"] for x in saved),
            "output_changed": sum(x["baseline_full"] != x["recheck_full"] for x in saved),
            "mean_edit_f1": {
                "baseline": sum(x["baseline_edit_f1"] for x in saved) / n,
                "recheck": sum(x["recheck_edit_f1"] for x in saved) / n},
            "statuses": dict(Counter(x["status"] for x in saved)),
            "warning": "Frozen development silver labels; union is a posthoc upper bound, not selected accuracy or factual support."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "split", "inspected_predictions", "baseline_predictions",
                "adapter", "output"):
        parser.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--start", type=int, default=100,
                        help="zero-based frozen row offset; default rows 101-130")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.start < 0 or not 1 <= args.count <= 30 or args.start + args.count > 300:
        parser.error("invalid frozen row range")
    rows = select_frozen_rows(args.data, args.split, args.inspected_predictions)
    baseline = read_jsonl(args.baseline_predictions)
    if len(rows) != 300 or len(baseline) != 300 or any(
            a["id"] != b["id"] or a["source"] != b["source"]
            for a, b in zip(rows, baseline)):
        parser.error("baseline and frozen rows are not paired")
    gp = checked_adapter(args.adapter, args.data)
    baseline_meta = json.loads((args.baseline_predictions.parent / "protocol.json")
                               .read_text(encoding="utf-8"))
    if (baseline_meta.get("adapter_weights_sha256") !=
            sha256(checkpoint_file(args.adapter, "adapter_model")) or
            baseline_meta.get("generator_protocol_sha256") !=
            sha256(args.adapter.parent / "protocol.json")):
        parser.error("adapter differs from saved V26 baseline")
    protocol = {"role": "v34_frozen_first_pass_recheck_pilot",
                "ids": [r["id"] for r in rows[args.start:args.start + args.count]],
                "start": args.start, "count": args.count,
                "baseline_sha256": sha256(args.baseline_predictions),
                "adapter_sha256": sha256(checkpoint_file(args.adapter, "adapter_model")),
                "code_sha256": sha256(Path(__file__))}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / "protocol.json"
    if protocol_file.is_file() and json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        parser.error("output protocol differs; use a new directory")
    protocol_file.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"V34 verified frozen rows {args.start + 1}-{args.start + args.count}", flush=True)
    if args.prepare_only:
        return
    row_dir = args.output / "completed_rows"
    row_dir.mkdir(exist_ok=True)
    pending = [i for i in range(args.count) if not (row_dir / f"{i:04d}.json").is_file()]
    if pending:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        if not torch.cuda.is_available():
            parser.error("CUDA GPU required")
        tokenizer = AutoTokenizer.from_pretrained(gp["model"])
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=dtype)
        base = AutoModelForCausalLM.from_pretrained(
            gp["model"], quantization_config=quant, device_map={"": 0},
            attn_implementation="sdpa")
        model = PeftModel.from_pretrained(base, args.adapter).eval()
        for i in pending:
            j = args.start + i
            result = row_result(rows[j], baseline[j], model, tokenizer, gp, torch)
            temp = row_dir / f"{i:04d}.json.tmp"
            temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temp.replace(row_dir / f"{i:04d}.json")
            print(f"V34 RECHECK {i + 1}/{args.count} "
                  f"baseline={result['baseline_exact']} recheck={result['recheck_exact']} "
                  f"status={result['status']}", flush=True)
    saved = [json.loads((row_dir / f"{i:04d}.json").read_text(encoding="utf-8"))
             for i in range(args.count)]
    if [x["id"] for x in saved] != protocol["ids"]:
        parser.error("saved rows differ from frozen IDs")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for item in saved:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    report = summarize(saved, args.start)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
