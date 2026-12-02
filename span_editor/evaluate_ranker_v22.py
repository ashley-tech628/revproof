"""Paired V21 generator evaluation with a train-only candidate ranker."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate import make_prediction, summarize
from span_editor.evaluate_focused_v17 import candidate_pool, generate
from span_editor.evaluate_v2 import inference_view
from span_editor.rank_candidates_v22 import rank_candidates
from span_editor.v2_data import load


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "v2_predictions", "v16_predictions", "adapter",
                 "ranker", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--baseline", type=Path,
                    help="Saved V21 first-valid predictions on the same ordered IDs")
    ap.add_argument("--max-rows", type=int, default=100)
    ap.add_argument("--max-candidates", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if min(args.max_rows, args.max_candidates) < 1:
        ap.error("limits must be positive")
    if not (args.adapter / "adapter_config.json").is_file():
        ap.error("V21 adapter missing")
    if not (args.ranker / "config.json").is_file():
        ap.error("V22 ranker missing")
    generator_protocol = json.loads((args.adapter.parent / "protocol.json").read_text(encoding="utf-8"))
    ranker_protocol = json.loads((args.ranker.parent / "protocol.json").read_text(encoding="utf-8"))
    if (generator_protocol.get("role") != "candidate_conditioned_generator_v21_pilot" or
            ranker_protocol.get("role") != "train_only_candidate_ranker_v22" or
            generator_protocol["v2_dev_sha256"] != sha256(args.data) or
            ranker_protocol["v2_dev_sha256"] != sha256(args.data)):
        ap.error("generator/ranker protocols disagree with development data")
    if args.max_candidates > ranker_protocol["candidate_count"]:
        ap.error("ranker was trained with a smaller candidate pool")
    rows = {r["id"]: r for r in load(args.data, "dev")}
    def jsonl(path):
        return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    v2 = jsonl(args.v2_predictions)[:args.max_rows]
    v16 = jsonl(args.v16_predictions)[:args.max_rows]
    if not v2 or len(v2) != len(v16):
        ap.error("paired V2/V16 predictions absent or incomplete")
    if len({x["id"] for x in v2}) != len(v2):
        ap.error("duplicate development IDs")
    for x, y in zip(v2, v16):
        row = rows.get(x["id"])
        if (row is None or y["id"] != x["id"] or
                row["source"] != x["source"] or row["gold"] != x["gold_full"]):
            ap.error("V2/V16 predictions are not paired with development data")
    baseline = jsonl(args.baseline)[:args.max_rows] if args.baseline else None
    if baseline is not None:
        if len(baseline) != len(v2) or any(x["id"] != b["id"] for x, b in zip(v2, baseline)):
            ap.error("V21 baseline predictions are not paired")
    protocol = {"role": "seen_paired_v22_ranked_candidates",
                "generator_protocol_sha256": sha256(args.adapter.parent / "protocol.json"),
                "ranker_protocol_sha256": sha256(args.ranker.parent / "protocol.json"),
                "data_sha256": sha256(args.data),
                "v2_predictions_sha256": sha256(args.v2_predictions),
                "v16_predictions_sha256": sha256(args.v16_predictions),
                "baseline_sha256": sha256(args.baseline) if args.baseline else None,
                "max_rows": args.max_rows, "max_candidates": args.max_candidates}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / "protocol.json"
    prediction_file = args.output / "predictions.jsonl"
    if protocol_file.exists() and json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        ap.error("output directory uses a different evaluation protocol")
    if prediction_file.exists() and not args.resume:
        ap.error("predictions already exist; pass --resume")
    protocol_file.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    completed = jsonl(prediction_file) if args.resume and prediction_file.exists() else []
    if len(completed) > len(v2) or any(x["id"] != v2[i]["id"] for i, x in enumerate(completed)):
        ap.error("resume prefix is not aligned")
    import torch
    from peft import PeftModel
    from transformers import (AutoModelForCausalLM,
                              AutoModelForSequenceClassification,
                              AutoTokenizer, BitsAndBytesConfig)
    if not torch.cuda.is_available():
        ap.error("CUDA GPU required")
    ranker_tokenizer = AutoTokenizer.from_pretrained(args.ranker, use_fast=True)
    ranker = AutoModelForSequenceClassification.from_pretrained(args.ranker).cuda().eval()
    model_name = generator_protocol["model"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    base = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=quant, device_map={"": 0},
        attn_implementation="sdpa")
    generator = PeftModel.from_pretrained(base, args.adapter).eval()
    with prediction_file.open("a" if args.resume else "w", encoding="utf-8") as stream:
        for position, (old, locator) in enumerate(zip(v2, v16), 1):
            if position <= len(completed):
                continue
            row = rows[old["id"]]
            source = inference_view(row)
            pool = candidate_pool(old, locator, args.max_candidates, first="v2")
            ordered = rank_candidates(source, pool, ranker, ranker_tokenizer,
                                      torch, ranker_protocol["max_length"])
            result = make_prediction(row, None, None, None, None, 80)
            trials = []
            selected = None
            for candidate in ordered:
                answer, status = generate(generator, tokenizer, source, candidate,
                                          generator_protocol["max_input_tokens"],
                                          generator_protocol["max_target_tokens"], torch)
                trials.append({**candidate, "answer": answer, "status": status})
                if answer and answer["phrase"]:
                    result = make_prediction(row, candidate["sentence_index"],
                                             candidate["start"], candidate["end"],
                                             answer["phrase"], 80)
                    selected = candidate
                    break
            saved = {"id": row["id"], "v2_forced": old["v2_forced"],
                     "v22_predicted": result, "ranked_candidates": ordered,
                     "trials": trials, "selected_candidate": selected}
            if baseline is not None:
                saved["v21_predicted"] = baseline[position - 1]["predicted"]
            completed.append(saved)
            stream.write(json.dumps(saved, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"V22 EVALUATE {position}/{len(v2)} exact={result['scores']['full_exact']} "
                  f"selected={selected['origin'] if selected else 'none'}", flush=True)
    conditions = ["v2_forced", "v22_predicted"]
    if baseline is not None:
        conditions.insert(1, "v21_predicted")
    summary = {"role": "seen_paired_v22_ranked_candidates", "n": len(completed),
               "candidate_budget": args.max_candidates,
               "conditions": {name: summarize(completed, name) for name in conditions},
               "selected_origins": dict(Counter(
                   x["selected_candidate"]["origin"] if x["selected_candidate"] else "none"
                   for x in completed)),
               "trial_statuses": dict(Counter(t["status"] for x in completed for t in x["trials"])),
               "warning": "Previously inspected silver development rows; factual support needs human review."}
    if baseline is not None:
        summary["paired_v21_gains"] = [x["id"] for x in completed if
            x["v22_predicted"]["scores"]["full_exact"] and
            not x["v21_predicted"]["scores"]["full_exact"]]
        summary["paired_v21_losses"] = [x["id"] for x in completed if
            x["v21_predicted"]["scores"]["full_exact"] and
            not x["v22_predicted"]["scores"]["full_exact"]]
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
