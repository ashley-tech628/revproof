"""Diagnose Qwen14 generation with gold edit location and cited evidence.

This is an oracle diagnostic on inspected development rows. Gold replacement
text is never included in the prompt. Do not report the result as end-to-end
performance or use it to tune on an untouched confirmation slice.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate import make_prediction, summarize
from span_editor.evaluate_qwen14_span import (MODEL, build_messages,
                                               candidate_view, parse_answer)
from span_editor.v2_data import load


def gold_context_view(row):
    """Use labels for location/reference selection, never for prompt text."""
    references = row["reference_ids"][:3]
    if not references:
        return None
    candidate = {"sentence_index": row["edit_index"],
                 "start": row["span_start"], "end": row["span_end"],
                 "evidence_id": references[0],
                 "infiller_evidence_ids": references, "phrase": ""}
    return candidate_view(row, {"candidates": [candidate]}, 1)[0]


def oracle_messages(row, view):
    messages = build_messages(row, [view], "boundary")
    messages[1]["content"] = (
        "The edit location and cited evidence have been selected for this "
        "diagnostic. Replace only the old text in candidate 0. Return a JSON "
        "object with candidate=0 and replacement, or candidate=null and "
        "replacement='' if the evidence does not support a correction.\n\n"
        + messages[1]["content"])
    return messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--v2-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=100)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-span-chars", type=int, default=120)
    args = parser.parse_args()
    if min(args.max_rows, args.max_input_tokens, args.max_new_tokens,
           args.max_span_chars) < 1:
        parser.error("all limits must be positive")
    prior = [json.loads(line) for line in args.v2_predictions.open(encoding="utf-8")
             if line.strip()][:args.max_rows]
    if not prior or len({item["id"] for item in prior}) != len(prior):
        parser.error("empty or duplicate V2 predictions")
    rows = {row["id"]: row for row in load(args.data, "dev")}
    for item in prior:
        row = rows.get(item["id"])
        if row is None or item["source"] != row["source"] or item["gold_full"] != row["gold"]:
            parser.error("V2 predictions do not match development data")
    protocol = {"role": "inspected_gold_location_reference_generation_oracle",
                "model": MODEL, "ids": [item["id"] for item in prior],
                "data_sha256": sha256(args.data),
                "v2_predictions_sha256": sha256(args.v2_predictions),
                "code_sha256": sha256(Path(__file__)),
                "max_input_tokens": args.max_input_tokens,
                "max_new_tokens": args.max_new_tokens,
                "max_span_chars": args.max_span_chars,
                "prompt_format": "boundary_gold_context",
                "gold_fields_in_prompt": False,
                "gold_fields_used_for_location_and_evidence": True,
                "quantization": "bitsandbytes nf4", "do_sample": False,
                "enable_thinking": False}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        parser.error("output directory contains another protocol")
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported()
        else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, device_map="auto", quantization_config=quantization).eval()
    revision = {"model_commit": getattr(model.config, "_commit_hash", None),
                "tokenizer_commit": tokenizer.init_kwargs.get("_commit_hash"),
                "torch": torch.__version__}
    revision_path = args.output / "model_revision.json"
    if revision_path.exists() and json.loads(revision_path.read_text(encoding="utf-8")) != revision:
        parser.error("cached model revision differs")
    revision_path.write_text(json.dumps(revision, indent=2), encoding="utf-8")

    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    results = []
    for position, item in enumerate(prior, 1):
        row = rows[item["id"]]
        cached = completed / f"{item['id']}.json"
        if cached.exists():
            result = json.loads(cached.read_text(encoding="utf-8"))
            if result["id"] != item["id"] or result["source"] != row["source"]:
                raise ValueError("cached oracle row does not match source")
        else:
            view = gold_context_view(row)
            answer, status, number, phrase, token_count = "", "no_cited_evidence", None, "", 0
            if view is not None:
                messages = oracle_messages(row, view)
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False)
                tokens = tokenizer(text, return_tensors="pt", truncation=False)
                token_count = tokens["input_ids"].shape[-1]
                if token_count > args.max_input_tokens:
                    status = "input_too_long"
                else:
                    tokens = {key: value.to(model.device) for key, value in tokens.items()}
                    with torch.inference_mode():
                        output = model.generate(
                            **tokens, do_sample=False, max_new_tokens=args.max_new_tokens,
                            pad_token_id=tokenizer.eos_token_id)
                    answer = tokenizer.decode(output[0][token_count:],
                                              skip_special_tokens=True)
                    number, phrase, status = parse_answer(
                        answer, [view], args.max_span_chars)
            if number is None:
                prediction = make_prediction(row, None, None, None, "", args.max_span_chars)
            else:
                prediction = make_prediction(
                    row, view["sentence_index"], view["start"], view["end"],
                    phrase, args.max_span_chars)
            result = {"id": item["id"], "source": row["source"],
                      "gold_full": row["gold"], "evidence": view["evidence"] if view else [],
                      "old_span": view["old_span"] if view else "",
                      "status": status, "input_tokens": token_count,
                      "raw_answer": answer, "oracle": prediction,
                      "v2_forced": item["v2_forced"]}
            temporary = cached.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temporary.replace(cached)
        results.append(result)
        print(f"QWEN14 ORACLE {position}/{len(prior)} status={result['status']} "
              f"exact={result['oracle']['scores']['full_exact']}", flush=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    summary = {"role": protocol["role"], "n": len(results),
               "statuses": dict(Counter(result["status"] for result in results)),
               "conditions": {name: summarize(results, name)
                              for name in ("v2_forced", "oracle")},
               "warning": "Gold location and cited references are oracle inputs. "
                          "This is not an end-to-end result or factual-support guarantee."}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output / "manual_review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "source", "old_span", "evidence",
                              "gold", "v2", "oracle", "status", "raw_answer",
                              "semantic_complete", "evidence_support", "notes"])
        writer.writeheader()
        for result in results:
            writer.writerow({"id": result["id"], "source": result["source"],
                             "old_span": result["old_span"],
                             "evidence": "\n".join(result["evidence"]),
                             "gold": result["gold_full"],
                             "v2": result["v2_forced"]["full"],
                             "oracle": result["oracle"]["full"],
                             "status": result["status"],
                             "raw_answer": result["raw_answer"]})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
