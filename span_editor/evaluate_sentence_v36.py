"""Paired V36 sentence generator versus frozen V26 14B, rows 101–130."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from evaluate_fruit_gate import lcs_f1
from span_editor.common import sha256
from span_editor.evaluate import edit_content_f1, reconstruct_at
from span_editor.evaluate_generator_v26 import checkpoint_file
from span_editor.evaluate_v2 import inference_view
from span_editor.focused_sentence_v36 import parse_sentence, prompt_messages
from span_editor.validate_locator_v25 import select_frozen_rows


START, COUNT = 100, 30


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def generate(model, tokenizer, source, location, max_input, max_target, torch):
    if location is None:
        return None, "no_location"
    messages = prompt_messages(source, location)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    ids = tokenizer(prompt, add_special_tokens=False).input_ids
    if len(ids) > max_input:
        return {"raw": None, "sentence": None, "input_tokens": len(ids)}, "input_too_long"
    batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    batch = {key: value.to(model.device) for key, value in batch.items()}
    with torch.inference_mode():
        output = model.generate(**batch, max_new_tokens=max_target,
                                do_sample=False, pad_token_id=tokenizer.pad_token_id)
    new_ids = output[0, batch["input_ids"].shape[1]:]
    raw = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    old = source["source_sentences"][location["sentence_index"]]
    sentence, status = parse_sentence(raw, old)
    if len(new_ids) >= max_target and int(new_ids[-1]) != tokenizer.eos_token_id:
        sentence, status = None, "output_truncated"
    return {"raw": raw, "sentence": sentence, "input_tokens": len(ids)}, status


def sentence_prediction(row, location, sentence):
    if sentence is None or location is None:
        index, replacement, full = None, row["old"], row["source"]
    else:
        index = location["sentence_index"]
        replacement = sentence
        full = reconstruct_at(row, index, replacement)
    correct_index = index == row["edit_index"]
    return {"sentence_index": index, "replacement": replacement, "full": full,
            "scores": {"full_exact": full == row["gold"],
                       "replacement_exact": correct_index and replacement == row["replacement"],
                       "changed": full != row["source"],
                       "replacement_lcs_f1": lcs_f1(replacement, row["replacement"])
                       if correct_index or index is None else 0.0,
                       "edit_content_f1": edit_content_f1(row["source"], full, row["gold"])}}


def run_row(row, baseline, model, tokenizer, protocol, torch):
    source = inference_view(row)
    result = {"id": row["id"], "source": row["source"], "gold": row["gold"],
              "old_sentence": row["old"], "silver_sentence": row["replacement"]}
    for condition, location in (("oracle", baseline["oracle_input"]),
                                ("predicted", baseline["selected_candidate"])):
        answer, status = generate(model, tokenizer, source, location,
                                  protocol["max_input_tokens"],
                                  protocol["max_target_tokens"], torch)
        sentence = answer["sentence"] if answer else None
        raw = sentence_prediction(row, location, sentence)
        old = baseline[condition]
        # Fallback is declared before scoring; it never depends on silver gold.
        chosen = raw if sentence is not None else old
        result[condition] = {"location": location, "answer": answer, "status": status,
                             "raw_prediction": raw, "chosen_prediction": chosen,
                             "baseline_prediction": old}
    return result


def condition_summary(saved, kind):
    old = [item[kind]["baseline_prediction"]["scores"] for item in saved]
    raw = [item[kind]["raw_prediction"]["scores"] for item in saved]
    chosen = [item[kind]["chosen_prediction"]["scores"] for item in saved]
    old_hits = [bool(x["full_exact"]) for x in old]
    new_hits = [bool(x["full_exact"]) for x in chosen]
    n = len(saved)
    return {"baseline_exact": sum(old_hits),
            "v36_raw_exact": sum(x["full_exact"] for x in raw),
            "v36_with_invalid_fallback_exact": sum(new_hits),
            "paired_gains": sum(b and not a for a, b in zip(old_hits, new_hits)),
            "paired_losses": sum(a and not b for a, b in zip(old_hits, new_hits)),
            "posthoc_union_exact": sum(a or b for a, b in zip(old_hits, new_hits)),
            "baseline_mean_edit_f1": sum(x["edit_content_f1"] for x in old) / n,
            "v36_mean_edit_f1": sum(x["edit_content_f1"] for x in chosen) / n,
            "changed_outputs": sum(item[kind]["baseline_prediction"]["full"] !=
                                   item[kind]["chosen_prediction"]["full"] for item in saved),
            "statuses": dict(Counter(item[kind]["status"] for item in saved))}


def summary(saved):
    return {"role": "v36_frozen_paired_sentence_generator_pilot",
            "n": len(saved), "rows_1_based": [START + 1, START + len(saved)],
            "oracle": condition_summary(saved, "oracle"),
            "predicted": condition_summary(saved, "predicted"),
            "warning": "Oracle uses silver location. Posthoc union is candidate headroom, not selected accuracy or factual support."}


def write_review(path, saved, rows):
    columns = ["row_1_based", "id", "old_sentence", "silver_sentence",
               "oracle_evidence", "baseline_oracle_sentence", "v36_oracle_sentence",
               "oracle_status", "oracle_gain", "oracle_loss", "predicted_old_sentence",
               "predicted_evidence", "baseline_predicted_sentence", "v36_predicted_sentence",
               "predicted_status", "predicted_gain", "predicted_loss",
               "complete_semantic_update", "evidence_supported", "old_contradiction_retained",
               "unsupported_extra_fact", "review_note"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for offset, (result, row) in enumerate(zip(saved, rows), START + 1):
            record = {"row_1_based": offset, "id": result["id"],
                      "old_sentence": result["old_sentence"],
                      "silver_sentence": result["silver_sentence"]}
            for kind in ("oracle", "predicted"):
                part = result[kind]
                loc = part["location"]
                old = part["baseline_prediction"]
                new = part["chosen_prediction"]
                record[kind + "_evidence"] = row["evidence_items"][loc["evidence_id"]] if loc else ""
                record["baseline_" + kind + "_sentence"] = old["replacement"]
                record["v36_" + kind + "_sentence"] = new["replacement"]
                record[kind + "_status"] = part["status"]
                record[kind + "_gain"] = int(new["scores"]["full_exact"] and not old["scores"]["full_exact"])
                record[kind + "_loss"] = int(old["scores"]["full_exact"] and not new["scores"]["full_exact"])
            loc = result["predicted"]["location"]
            record["predicted_old_sentence"] = row["source_sentences"][loc["sentence_index"]] if loc else ""
            writer.writerow(record)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "inspected_predictions", "baseline_predictions",
                 "adapter", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--limit", type=int, default=COUNT)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.limit <= COUNT:
        ap.error("limit must be 1..30")
    frozen = select_frozen_rows(args.data, args.split, args.inspected_predictions)
    baseline = read_jsonl(args.baseline_predictions)
    if len(frozen) != 300 or len(baseline) != 300 or any(
            a["id"] != b["id"] or a["source"] != b["source"] or a["gold"] != b["gold"]
            for a, b in zip(frozen, baseline)):
        ap.error("V26 baseline and frozen development rows do not match")
    model_pf = args.adapter.parent / "protocol.json"
    if not model_pf.is_file() or not (args.adapter / "adapter_config.json").is_file():
        ap.error("V36 adapter and protocol are missing")
    training = json.loads(model_pf.read_text(encoding="utf-8"))
    base_meta = json.loads((args.baseline_predictions.parent / "protocol.json")
                           .read_text(encoding="utf-8"))
    if (training.get("role") != "v36_short_sentence_qwen14_continuation" or
            training.get("model") != "Qwen/Qwen3-14B" or
            training.get("source_sha256", {}).get(str(args.data)) != sha256(args.data) or
            training.get("base_adapter_sha256") != base_meta.get("adapter_weights_sha256") or
            training.get("base_protocol_sha256") != base_meta.get("generator_protocol_sha256") or
            training.get("format_sha256") != sha256(Path(__file__).with_name("focused_sentence_v36.py")) or
            training.get("alignment_sha256") != sha256(Path(__file__).with_name("table_alignment_v36.py"))):
        ap.error("V36 adapter is not paired with the V26 baseline and frozen data")
    protocol = {"role": "v36_frozen_paired_sentence_generator_pilot",
                "model": training["model"], "ids": [r["id"] for r in frozen[START:START+COUNT]],
                "baseline_sha256": sha256(args.baseline_predictions),
                "split_sha256": sha256(args.split),
                "adapter_sha256": sha256(checkpoint_file(args.adapter, "adapter_model")),
                "train_protocol_sha256": sha256(model_pf),
                "code_sha256": sha256(Path(__file__))}
    args.output.mkdir(parents=True, exist_ok=True)
    pf = args.output / "protocol.json"
    if pf.is_file() and json.loads(pf.read_text(encoding="utf-8")) != protocol:
        ap.error("output protocol differs; choose a new directory")
    pf.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("V36 verified frozen rows 101-130 and exact 14B adapter lineage", flush=True)
    if args.prepare_only:
        return
    row_dir = args.output / "completed_rows"
    row_dir.mkdir(exist_ok=True)
    pending = [i for i in range(args.limit) if not (row_dir / f"{i:04d}.json").is_file()]
    if pending:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        if not torch.cuda.is_available():
            ap.error("CUDA GPU required")
        tok = AutoTokenizer.from_pretrained(training["model"])
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=dtype)
        base = AutoModelForCausalLM.from_pretrained(training["model"],
            quantization_config=quant, device_map={"": 0}, attn_implementation="sdpa")
        model = PeftModel.from_pretrained(base, args.adapter).eval()
        for i in pending:
            j = START + i
            result = run_row(frozen[j], baseline[j], model, tok, training, torch)
            temp = row_dir / f"{i:04d}.json.tmp"
            temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temp.replace(row_dir / f"{i:04d}.json")
            print(f"V36 EVAL {i+1}/{args.limit} "
                  f"oracle={result['oracle']['chosen_prediction']['scores']['full_exact']} "
                  f"predicted={result['predicted']['chosen_prediction']['scores']['full_exact']}",
                  flush=True)
    saved = [json.loads((row_dir / f"{i:04d}.json").read_text(encoding="utf-8"))
             for i in range(args.limit)]
    if [s["id"] for s in saved] != protocol["ids"][:args.limit]:
        ap.error("completed rows have wrong frozen IDs")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in saved:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    result = summary(saved)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_review(args.output / "manual_review.csv", saved,
                 frozen[START:START+args.limit])
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
