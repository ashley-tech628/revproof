"""Paired zero-shot Qwen3-30B pilot on frozen rows 101–130.

The oracle condition uses saved silver locations and is diagnostic only.
The predicted condition uses the *same* previously selected location as V26.
No gold field enters a generation prompt. A 30B output is never used to
choose a location or an evidence item.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate import make_prediction
from span_editor.evaluate_generator_v26 import checked_adapter, checkpoint_file
from span_editor.evaluate_v2 import inference_view
from span_editor.focused_v17 import parse_answer, prompt_messages
from span_editor.validate_locator_v25 import select_frozen_rows


MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
START = 100
COUNT = 30


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def generate(model, tokenizer, source, location, max_input, max_target, torch):
    if location is None:
        return None, "no_location"
    messages = prompt_messages(source, location["sentence_index"],
                               location["start"], location["end"],
                               location["evidence_id"])
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    ids = tokenizer(prompt, add_special_tokens=False).input_ids
    if len(ids) > max_input:
        return {"raw": None, "phrase": None, "input_tokens": len(ids)}, "input_too_long"
    batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    batch = {k: v.to(model.device) for k, v in batch.items()}
    with torch.inference_mode():
        output = model.generate(**batch, max_new_tokens=max_target,
                                do_sample=False, pad_token_id=tokenizer.pad_token_id)
    raw = tokenizer.decode(output[0, batch["input_ids"].shape[1]:],
                           skip_special_tokens=True).strip()
    old = source["source_sentences"][location["sentence_index"]]
    phrase, status = parse_answer(raw, old[location["start"]:location["end"]])
    return {"raw": raw, "phrase": phrase, "input_tokens": len(ids)}, status


def one_condition(row, baseline_prediction, source, location,
                  model, tokenizer, max_input, max_target, torch):
    answer, status = generate(model, tokenizer, source, location,
                              max_input, max_target, torch)
    phrase = answer.get("phrase") if answer else None
    raw_prediction = make_prediction(
        row, location["sentence_index"] if phrase else None,
        location["start"] if phrase else None,
        location["end"] if phrase else None, phrase, 80)
    # Only malformed/abstained 30B outputs fall back to the paired 14B output.
    chosen = raw_prediction if phrase else baseline_prediction
    return {"location": location, "answer": answer, "status": status,
            "raw_prediction": raw_prediction, "fallback_prediction": chosen}


def run_row(row, baseline, model, tokenizer, max_input, max_target, torch):
    source = inference_view(row)
    output = {"id": row["id"], "source": row["source"], "gold": row["gold"]}
    for kind, location in (("oracle", baseline["oracle_input"]),
                           ("predicted", baseline["selected_candidate"])):
        output["baseline_" + kind] = baseline[kind]
        output[kind] = one_condition(
            row, baseline[kind], source, location, model, tokenizer,
            max_input, max_target, torch)
    return output


def condition_summary(saved, kind):
    baseline = [x["baseline_" + kind]["scores"] for x in saved]
    raw = [x[kind]["raw_prediction"]["scores"] for x in saved]
    chosen = [x[kind]["fallback_prediction"]["scores"] for x in saved]
    old_hits = [bool(x["full_exact"]) for x in baseline]
    new_hits = [bool(x["full_exact"]) for x in chosen]
    n = len(saved)
    return {"baseline_exact": sum(old_hits),
            "model_raw_exact": sum(x["full_exact"] for x in raw),
            "model_with_invalid_fallback_exact": sum(new_hits),
            "paired_gains": sum(b and not a for a, b in zip(old_hits, new_hits)),
            "paired_losses": sum(a and not b for a, b in zip(old_hits, new_hits)),
            "posthoc_union_exact": sum(a or b for a, b in zip(old_hits, new_hits)),
            "baseline_mean_edit_f1": sum(x["edit_content_f1"] for x in baseline) / n,
            "model_with_fallback_mean_edit_f1": sum(x["edit_content_f1"] for x in chosen) / n,
            "statuses": dict(Counter(x[kind]["status"] for x in saved))}


def write_review(path, saved, rows):
    names = ["row_1_based", "id", "old_sentence", "oracle_evidence",
             "silver_sentence", "baseline_oracle_sentence", "new_oracle_sentence",
             "oracle_status", "predicted_old_sentence", "predicted_evidence",
             "baseline_predicted_sentence",
             "new_predicted_sentence", "predicted_status", "baseline_predicted_exact",
             "new_predicted_exact", "complete_semantic_update", "evidence_supported",
             "unsupported_extra_fact", "review_note"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        for i, (item, row) in enumerate(zip(saved, rows), START + 1):
            loc = item["oracle"]["location"]
            oracle_evidence = (row["evidence_items"][loc["evidence_id"]]
                               if loc else "")
            predicted_loc = item["predicted"]["location"]
            predicted_evidence = (row["evidence_items"][predicted_loc["evidence_id"]]
                                  if predicted_loc else "")
            predicted_old = (row["source_sentences"][predicted_loc["sentence_index"]]
                             if predicted_loc else "")
            writer.writerow({"row_1_based": i, "id": item["id"],
                             "old_sentence": row["old"],
                             "oracle_evidence": oracle_evidence,
                             "silver_sentence": row["replacement"],
                             "baseline_oracle_sentence": item["baseline_oracle"]["replacement"],
                             "new_oracle_sentence": item["oracle"]["fallback_prediction"]["replacement"],
                             "oracle_status": item["oracle"]["status"],
                             "predicted_old_sentence": predicted_old,
                             "predicted_evidence": predicted_evidence,
                             "baseline_predicted_sentence": item["baseline_predicted"]["replacement"],
                             "new_predicted_sentence": item["predicted"]["fallback_prediction"]["replacement"],
                             "predicted_status": item["predicted"]["status"],
                             "baseline_predicted_exact": item["baseline_predicted"]["scores"]["full_exact"],
                             "new_predicted_exact": item["predicted"]["fallback_prediction"]["scores"]["full_exact"]})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "inspected_predictions", "baseline_predictions",
                 "adapter", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--limit", type=int, default=COUNT,
                    help="Run first N of the fixed 30 rows; rerun with 30 to resume")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.limit <= COUNT:
        ap.error("limit must be 1..30")
    rows = select_frozen_rows(args.data, args.split, args.inspected_predictions)
    baseline = read_jsonl(args.baseline_predictions)
    if len(rows) != 300 or len(baseline) != 300 or any(
            row["id"] != item["id"] or row["source"] != item["source"] or
            row["gold"] != item["gold"] for row, item in zip(rows, baseline)):
        ap.error("saved V26 baseline is not paired with the frozen development split")
    base_protocol = checked_adapter(args.adapter, args.data)
    baseline_meta = json.loads((args.baseline_predictions.parent / "protocol.json")
                               .read_text(encoding="utf-8"))
    if (baseline_meta.get("adapter_weights_sha256") !=
            sha256(checkpoint_file(args.adapter, "adapter_model")) or
            baseline_meta.get("generator_protocol_sha256") !=
            sha256(args.adapter.parent / "protocol.json")):
        ap.error("14B adapter differs from the paired saved V26 baseline")
    protocol = {"role": "v35_frozen_qwen30b_zero_shot_capacity_pilot",
                "model": MODEL, "zero_shot": True, "rows_1_based": [101, 130],
                "ids": [r["id"] for r in rows[START:START + COUNT]],
                "max_input_tokens": base_protocol["max_input_tokens"],
                "max_target_tokens": base_protocol["max_target_tokens"],
                "data_sha256": sha256(args.data), "split_sha256": sha256(args.split),
                "baseline_sha256": sha256(args.baseline_predictions),
                "adapter_sha256": sha256(checkpoint_file(args.adapter, "adapter_model")),
                "prompt_sha256": sha256(Path(__file__).with_name("focused_v17.py")),
                "code_sha256": sha256(Path(__file__))}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / "protocol.json"
    if protocol_file.is_file() and json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        ap.error("output protocol changed; choose a new directory")
    protocol_file.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("V35 verified fixed frozen rows 101-130 and paired 14B adapter", flush=True)
    if args.prepare_only:
        return
    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    pending = [i for i in range(args.limit) if not (completed / f"{i:04d}.json").is_file()]
    if pending:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        if not torch.cuda.is_available():
            ap.error("CUDA GPU required for the 30B pilot")
        free, total = torch.cuda.mem_get_info()
        print(f"V35 GPU free={free / 2**30:.1f} GiB total={total / 2**30:.1f} GiB", flush=True)
        if free < 20 * 2**30:
            ap.error("less than 20 GiB free; stop other GPU processes before loading 30B")
        tokenizer = AutoTokenizer.from_pretrained(MODEL)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=dtype)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, quantization_config=quant, device_map={"": 0},
            attn_implementation="sdpa", dtype=dtype).eval()
        print(f"V35 model loaded; allocated={torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
        for i in pending:
            j = START + i
            item = run_row(rows[j], baseline[j], model, tokenizer,
                           protocol["max_input_tokens"],
                           protocol["max_target_tokens"], torch)
            temporary = completed / f"{i:04d}.json.tmp"
            temporary.write_text(json.dumps(item, ensure_ascii=False), encoding="utf-8")
            temporary.replace(completed / f"{i:04d}.json")
            print(f"V35 30B {i + 1}/{COUNT} "
                  f"oracle={item['oracle']['fallback_prediction']['scores']['full_exact']} "
                  f"predicted={item['predicted']['fallback_prediction']['scores']['full_exact']} "
                  f"status={item['predicted']['status']}", flush=True)
    saved = [json.loads((completed / f"{i:04d}.json").read_text(encoding="utf-8"))
             for i in range(args.limit)]
    if [x["id"] for x in saved] != protocol["ids"][:args.limit]:
        ap.error("saved rows have different IDs")
    summary = {"role": protocol["role"], "n": len(saved), "target_n": COUNT,
               "oracle": condition_summary(saved, "oracle"),
               "predicted": condition_summary(saved, "predicted"),
               "warning": "Zero-shot 30B versus trained 14B at identical locations. Oracle uses silver location. Posthoc union and silver exact are not achieved factual-support rates."}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for item in saved:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    write_review(args.output / "manual_review.csv", saved,
                 rows[START:START + args.limit])
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
