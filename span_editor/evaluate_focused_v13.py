"""Evaluate a single-candidate Qwen editor against paired V2 predictions."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate import make_prediction, summarize
from span_editor.evaluate_qwen14_span import (MODEL, boundary_checks,
                                               candidate_view, parse_answer,
                                               proposed_prediction)
from span_editor.evaluate_v2 import inference_view
from span_editor.focused_v13 import focused_messages
from span_editor.probe_qwen14_oracle import gold_context_view
from span_editor.v2_data import load


def select_prediction(row, views, attempts, max_span_chars):
    """Take the first valid, splice-safe update in V2 candidate order."""
    for index, attempt in enumerate(attempts):
        if attempt.get("status") == "input_too_long":
            continue
        number, phrase, status = parse_answer(attempt["answer"], [views[index]],
                                               max_span_chars)
        attempt["status"] = status
        if number is None:
            continue
        issues = boundary_checks(views[index], phrase)
        attempt["boundary_issues"] = issues
        if issues:
            continue
        prediction = proposed_prediction(row, [views[index]], number, phrase,
                                         max_span_chars)
        if prediction["scores"]["changed"]:
            return prediction, index
    return make_prediction(row, None, None, None, "", max_span_chars), None


def evaluate_rows(args, prior, rows, tokenizer, model):
    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    results = []
    import torch

    for position, item in enumerate(prior, 1):
        row = rows[item["id"]]
        cached = completed / f"{item['id']}.json"
        if cached.exists():
            result = json.loads(cached.read_text(encoding="utf-8"))
            if result["id"] != item["id"] or result["source"] != row["source"]:
                raise ValueError("cached prediction does not match source")
        else:
            if args.mode == "oracle":
                oracle = gold_context_view(row)
                views = [oracle] if oracle else []
            else:
                views = candidate_view(inference_view(row), item,
                                       args.max_candidates)
            attempts = []
            for view in views:
                messages = focused_messages(row, view)
                rendered = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False)
                tokens = tokenizer(rendered, return_tensors="pt", truncation=False)
                length = tokens["input_ids"].shape[-1]
                if length > args.max_input_tokens:
                    attempts.append({"status": "input_too_long", "answer": "",
                                     "input_tokens": length})
                    continue
                tokens = {key: value.to(model.device) for key, value in tokens.items()}
                with torch.inference_mode():
                    output = model.generate(
                        **tokens, do_sample=False, max_new_tokens=args.max_new_tokens,
                        pad_token_id=tokenizer.eos_token_id)
                decoded = tokenizer.decode(output[0][length:], skip_special_tokens=True)
                attempts.append({"answer": decoded, "input_tokens": length})
                _, selected = select_prediction(row, views[:len(attempts)], attempts,
                                                args.max_span_chars)
                if selected is not None:
                    break
            focused, selected = select_prediction(row, views, attempts,
                                                  args.max_span_chars)
            fallback = (focused if focused["scores"]["changed"] or
                        args.mode == "oracle" else item["v2_forced"])
            result = {"id": item["id"], "source": row["source"],
                      "gold_full": row["gold"], "candidate_views": views,
                      "attempts": attempts, "selected_candidate": selected,
                      "v2_forced": item["v2_forced"], "focused": focused,
                      "fallback": fallback}
            temporary = cached.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temporary.replace(cached)
        results.append(result)
        print(f"FOCUSED V13 {args.mode} {position}/{len(prior)} "
              f"exact={result['focused']['scores']['full_exact']} "
              f"chosen={result['selected_candidate']}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--v2-predictions", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("predicted", "oracle"), default="predicted")
    parser.add_argument("--max-rows", type=int, default=20)
    parser.add_argument("--max-candidates", type=int, default=2)
    parser.add_argument("--max-input-tokens", type=int, default=768)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--max-span-chars", type=int, default=160)
    args = parser.parse_args()
    if min(args.max_rows, args.max_candidates, args.max_input_tokens,
           args.max_new_tokens, args.max_span_chars) < 1:
        parser.error("all limits must be positive")
    prior = [json.loads(line) for line in args.v2_predictions.open(encoding="utf-8")
             if line.strip()][:args.max_rows]
    if not prior or len({item["id"] for item in prior}) != len(prior):
        parser.error("empty or duplicate V2 predictions")
    rows = {row["id"]: row for row in load(args.data, "dev")}
    for item in prior:
        row = rows.get(item["id"])
        if row is None or row["source"] != item["source"] or row["gold"] != item["gold_full"]:
            parser.error("V2 predictions do not match development data")
    if args.adapter:
        config = args.adapter / "adapter_config.json"
        weights = args.adapter / "adapter_model.safetensors"
        meta = args.adapter.parent / "protocol.json"
        if not config.is_file() or not weights.is_file() or not meta.is_file():
            parser.error("missing focused adapter or protocol")
        adapter_protocol = json.loads(meta.read_text(encoding="utf-8"))
        if (adapter_protocol.get("role") !=
                "crossfit_conditioned_single_candidate_qwen14_v13" or
                adapter_protocol.get("model") != MODEL):
            parser.error("adapter is not a focused v13 Qwen14 model")
        if args.max_input_tokens != adapter_protocol["max_input_tokens"]:
            parser.error("evaluation input-token limit differs from adapter training")
    protocol = {"role": "focused_qwen14_v13_oracle_diagnostic" if args.mode == "oracle"
                else "seen_focused_qwen14_v13_paired_diagnostic",
                "model": MODEL, "mode": args.mode,
                "ids": [item["id"] for item in prior],
                "data_sha256": sha256(args.data),
                "v2_predictions_sha256": sha256(args.v2_predictions),
                "code_sha256": sha256(Path(__file__)),
                "focused_code_sha256": sha256(Path(__file__).with_name("focused_v13.py")),
                "adapter_protocol_sha256": sha256(args.adapter.parent / "protocol.json")
                if args.adapter else None,
                "adapter_weights_sha256": sha256(args.adapter / "adapter_model.safetensors")
                if args.adapter else None,
                "max_candidates": args.max_candidates,
                "max_input_tokens": args.max_input_tokens,
                "max_new_tokens": args.max_new_tokens,
                "max_span_chars": args.max_span_chars,
                "gold_location_and_reference": args.mode == "oracle",
                "do_sample": False, "enable_thinking": False}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        parser.error("output directory contains another protocol")
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported()
        else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, device_map="auto", quantization_config=quant)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    results = evaluate_rows(args, prior, rows, tokenizer, model)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    summary = {"role": protocol["role"], "n": len(results), "mode": args.mode,
               "conditions": {name: summarize(results, name)
                              for name in ("v2_forced", "focused", "fallback")},
               "attempt_statuses": dict(Counter(
                   attempt.get("status", "not_parsed") for result in results
                   for attempt in result["attempts"])),
               "selected": sum(result["selected_candidate"] is not None
                               for result in results),
               "warning": "Oracle mode uses gold location and citations. "
                          "Silver exact does not establish factual support."}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output / "manual_review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "source", "evidence", "gold",
                              "v2", "focused", "fallback", "selected_candidate",
                              "candidate_views", "attempts", "semantic_complete",
                              "evidence_support", "notes"])
        writer.writeheader()
        for result in results:
            index = result["selected_candidate"]
            evidence = (result["candidate_views"][index]["evidence"]
                        if index is not None else
                        result["candidate_views"][0]["evidence"]
                        if result["candidate_views"] else [])
            writer.writerow({"id": result["id"], "source": result["source"],
                             "evidence": "\n".join(evidence), "gold": result["gold_full"],
                             "v2": result["v2_forced"]["full"],
                             "focused": result["focused"]["full"],
                             "fallback": result["fallback"]["full"],
                             "selected_candidate": index,
                             "candidate_views": json.dumps(result["candidate_views"],
                                                           ensure_ascii=False),
                             "attempts": json.dumps(result["attempts"], ensure_ascii=False)})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
