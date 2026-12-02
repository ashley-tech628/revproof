"""Paired V2-continuation test on saved V2 locations and evidence candidates."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from fruit_span import prompt
from span_editor.common import write_json
from span_editor.evaluate import generate, make_prediction, summarize
from span_editor.evaluate_v2 import (choose_candidate, inference_view,
                                     phrase_checks)
from span_editor.evaluate_window_v11 import read_jsonl, relaxed_silver
from span_editor.full_edits_v10 import sha256
from span_editor.train_infiller_v2 import referenced_view
from span_editor.train_window_v11 import adapter_weights
from span_editor.v2_data import load
from span_editor.v4_plan import _NUMBER


def candidate_prompt(source, item):
    index = item["sentence_index"]
    evidence_ids = item.get("infiller_evidence_ids") or [item["evidence_id"]]
    evidence = " ".join(f"({i}) {source['evidence_items'][i]}" for i in evidence_ids)
    sentences = source["source_sentences"]
    draft = {"old": sentences[index],
             "previous": sentences[index - 1] if index else "",
             "next": sentences[index + 1] if index + 1 < len(sentences) else "",
             "evidence": evidence}
    return prompt(draft, item["start"], item["end"]), evidence


def prediction(row, candidate, max_chars):
    if candidate is None:
        return make_prediction(row, None, None, None, "", max_chars)
    return make_prediction(row, candidate["sentence_index"], candidate["start"],
                           candidate["end"], candidate["phrase"], max_chars)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--v2-predictions", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=20)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--min-selector-prob", type=float, default=0.5)
    parser.add_argument("--min-span-score", type=float, default=0.0)
    args = parser.parse_args()
    if min(args.max_rows, args.max_candidates) < 1:
        parser.error("row and candidate limits must be positive")
    protocol_path = args.adapter.parent / "protocol.json"
    if not protocol_path.is_file() or not (args.adapter / "adapter_config.json").is_file():
        parser.error("missing refined adapter or protocol")
    training = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (training.get("role") != "v2_short_span_replay_continuation" or
            training.get("v2_dev_sha256") != sha256(args.data)):
        parser.error("refined adapter role or development data hash mismatch")
    saved = list(read_jsonl(args.v2_predictions))[:args.max_rows]
    if not saved or len({item["id"] for item in saved}) != len(saved):
        parser.error("empty or duplicate V2 predictions")
    gold = {row["id"]: row for row in load(args.data, "dev")}
    for item in saved:
        row = gold.get(item["id"])
        if row is None or item["source"] != row["source"] or item["gold_full"] != row["gold"]:
            parser.error("V2 predictions do not match development rows")
    run = {"role": "seen_paired_v2_short_replay_diagnostic",
           "ids": [item["id"] for item in saved],
           "data_sha256": sha256(args.data),
           "v2_predictions_sha256": sha256(args.v2_predictions),
           "training_protocol_sha256": sha256(protocol_path),
           "adapter_weights_sha256": sha256(adapter_weights(args.adapter)),
           "max_candidates": args.max_candidates,
           "min_selector_prob": args.min_selector_prob,
           "min_span_score": args.min_span_score,
           "warning": "Seen silver development data; semantic success needs review."}
    args.output.mkdir(parents=True, exist_ok=True)
    run_path = args.output / "evaluation_protocol.json"
    if run_path.is_file() and json.loads(run_path.read_text(encoding="utf-8")) != run:
        parser.error("evaluation output belongs to a different checkpoint or protocol")
    write_json(run_path, run)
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
                                                 quantization_config=quant,
                                                 device_map="auto")
    editor = PeftModel.from_pretrained(base, str(args.adapter)).eval()
    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    results = []
    max_chars = training["max_span_chars"]
    for index, prior in enumerate(saved):
        row = gold[prior["id"]]
        file = completed / f"{index:04d}.json"
        if file.is_file():
            result = json.loads(file.read_text(encoding="utf-8"))
            if result["id"] != row["id"]:
                parser.error("completed row ID mismatch")
        else:
            source = inference_view(row)
            candidates = []
            for original in prior["candidates"][:args.max_candidates]:
                if (not 0 <= original["sentence_index"] < len(source["source_sentences"]) or
                        not 0 <= original["evidence_id"] < len(source["evidence_items"])):
                    parser.error("V2 candidate index outside input")
                old = source["source_sentences"][original["sentence_index"]]
                question, evidence = candidate_prompt(source, original)
                phrase = generate(editor, tokenizer, question,
                                  training["max_input_length"],
                                  training["max_target_length"], torch)
                checks = phrase_checks(phrase, old[original["start"]:original["end"]],
                                       evidence, old, max_chars)
                candidate = {**original, "phrase": phrase, "checks": checks}
                candidate["full_exact"] = bool(not checks and
                                               prediction(row, candidate, max_chars)["scores"]["full_exact"])
                candidates.append(candidate)
            forced, gated = choose_candidate(candidates, args.min_selector_prob,
                                             args.min_span_score)
            oracle_view = referenced_view(row)
            oracle_phrase = (generate(editor, tokenizer, prompt(oracle_view),
                                      training["max_input_length"],
                                      training["max_target_length"], torch)
                             if oracle_view else None)
            oracle = make_prediction(row, row["edit_index"], row["span_start"],
                                     row["span_end"], oracle_phrase, max_chars)
            result = {"id": row["id"], "source": row["source"],
                      "gold_full": row["gold"],
                      "numeric": bool(set(_NUMBER.findall(row["replacement"])) -
                                      set(_NUMBER.findall(row["old"]))),
                      "v2_forced": prior["v2_forced"],
                      "v2_gated": prior["v2_gated"],
                      "v2_oracle": prior["v2_oracle_gold_location_and_references"],
                      "candidates": candidates,
                      "refined_forced": prediction(row, forced, max_chars),
                      "refined_gated": prediction(row, gated, max_chars),
                      "refined_oracle": oracle}
            result["relaxed_silver"] = {name: relaxed_silver(row, result[name])
                                        for name in ("v2_forced", "refined_forced")}
            temp = file.with_suffix(".tmp")
            temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temp.replace(file)
        results.append(result)
        print(f"V2 REFINE EVALUATE {index + 1}/{len(saved)} "
              f"exact={result['refined_forced']['scores']['full_exact']} "
              f"oracle={result['refined_oracle']['scores']['full_exact']}", flush=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    summary = {"role": run["role"], "n": len(results),
               "conditions": {name: summarize(results, name) for name in
                              ("v2_forced", "v2_gated", "v2_oracle",
                               "refined_forced", "refined_gated", "refined_oracle")},
               "candidate_exact_upper_bound": sum(any(
                   c["full_exact"] for c in r["candidates"]) for r in results),
               "relaxed_silver_review_hints": {name: {
                   metric: sum(r["relaxed_silver"][name][metric] for r in results)
                   for metric in ("normalized_exact", "high_overlap_review_candidate")}
                   for name in ("v2_forced", "refined_forced")},
               "numeric": {"n": sum(r["numeric"] for r in results),
                           "refined_exact": sum(r["numeric"] and
                                                r["refined_forced"]["scores"]["full_exact"]
                                                for r in results)},
               "candidate_rejections": dict(Counter(reason for r in results
                                                    for c in r["candidates"]
                                                    for reason in c["checks"])),
               "warning": run["warning"]}
    write_json(args.output / "summary.json", summary)
    with (args.output / "manual_review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "id", "source", "silver_target", "evidence", "v2_revision",
            "refined_revision", "v2_exact", "refined_exact", "v2_primary_fact_hit",
            "refined_primary_fact_hit", "review_notes"))
        writer.writeheader()
        for result in results:
            writer.writerow({"id": result["id"], "source": result["source"],
                             "silver_target": result["gold_full"],
                             "evidence": gold[result["id"]]["evidence"],
                             "v2_revision": result["v2_forced"]["full"],
                             "refined_revision": result["refined_forced"]["full"],
                             "v2_exact": result["v2_forced"]["scores"]["full_exact"],
                             "refined_exact": result["refined_forced"]["scores"]["full_exact"],
                             "v2_primary_fact_hit": "", "refined_primary_fact_hit": "",
                             "review_notes": ""})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
