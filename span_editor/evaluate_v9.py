"""Paired V9 generator diagnostic on saved V2 sentence/span candidates.

V2 predictions supply predicted candidates only. Gold fields are checked and
used for scoring after inference, never for prompts or candidate selection.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from span_editor.common import sha256, write_json
from span_editor.evaluate import generate, make_prediction, summarize
from span_editor.evaluate_v2 import inference_view
from span_editor.v2_data import load
from span_editor.v9_plan import evidence_slots, prompt, realize


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def first_valid(candidates, min_probability=None, min_span_score=None):
    eligible = [c for c in candidates if c["reason"] is None]
    if min_probability is not None:
        eligible = [c for c in eligible if c["selector_probability"] >= min_probability]
    if min_span_score is not None:
        eligible = [c for c in eligible if c["score_above_null"] >= min_span_score]
    return min(eligible, key=lambda c: (-c["rank_score"], c["pair_rank"],
                                     c["span_rank"])) if eligible else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True,
                    help="The V2 development JSONL used for saved V2 candidates")
    ap.add_argument("--v2-predictions", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=20)
    ap.add_argument("--max-candidates", type=int, default=8)
    ap.add_argument("--min-selector-prob", type=float, default=0.5)
    ap.add_argument("--min-span-score", type=float, default=0.0)
    args = ap.parse_args()
    if min(args.max_rows, args.max_candidates) < 1 or not 0 <= args.min_selector_prob <= 1:
        ap.error("invalid diagnostic limits")
    protocol_path = args.adapter.parent / "protocol.json"
    if not protocol_path.is_file() or not (args.adapter / "adapter_config.json").is_file():
        ap.error("missing trained V9 adapter or protocol")
    training = json.loads(protocol_path.read_text(encoding="utf-8"))
    if training.get("role") != "field_copy_span_infiller_v9":
        ap.error("not a V9 adapter")
    baseline = list(read_jsonl(args.v2_predictions))[:args.max_rows]
    if not baseline or len({item["id"] for item in baseline}) != len(baseline):
        ap.error("missing or duplicate V2 predictions")
    gold = {row["id"]: row for row in load(args.data, "dev")}
    for item in baseline:
        row = gold.get(item["id"])
        if row is None or item["source"] != row["source"] or item["gold_full"] != row["gold"]:
            ap.error("V2 prediction/data mismatch")
    run = {"role": "seen_paired_v9_candidate_diagnostic",
           "ids": [item["id"] for item in baseline],
           "v2_predictions_sha256": sha256(args.v2_predictions),
           "data_sha256": sha256(args.data),
           "training_protocol_sha256": sha256(protocol_path),
           "max_candidates": args.max_candidates,
           "min_selector_prob": args.min_selector_prob,
           "min_span_score": args.min_span_score,
           "warning": "Previously inspected silver development data; not a blind test."}
    args.output.mkdir(parents=True, exist_ok=True)
    run_path = args.output / "evaluation_protocol.json"
    if run_path.exists() and json.loads(run_path.read_text(encoding="utf-8")) != run:
        ap.error("output has a different V9 evaluation protocol")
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
    model = PeftModel.from_pretrained(base, str(args.adapter)).eval()
    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    results = []
    for index, prior in enumerate(baseline):
        row = gold[prior["id"]]
        file = completed / f"{index:04d}.json"
        if file.exists():
            result = json.loads(file.read_text(encoding="utf-8"))
            if result["id"] != row["id"]:
                ap.error("saved result ID mismatch")
        else:
            source = inference_view(row)
            candidates = []
            for candidate in prior["candidates"][:args.max_candidates]:
                sentence_index = candidate["sentence_index"]
                evidence_id = candidate["evidence_id"]
                start, end = candidate["start"], candidate["end"]
                if (not 0 <= sentence_index < len(source["source_sentences"]) or
                        not 0 <= evidence_id < len(source["evidence_items"]) or
                        not 0 <= start < end <= len(source["source_sentences"][sentence_index])):
                    ap.error("malformed saved V2 candidate")
                item = source["evidence_items"][evidence_id]
                slots = evidence_slots(item, training["max_slots"])
                question = prompt(source["source_sentences"], sentence_index,
                                  start, end, evidence_id, item, slots)
                answer = generate(model, tokenizer, question,
                                  training["max_input_length"],
                                  training["max_target_length"], torch)
                phrase, slot, reason = realize(
                    answer, slots,
                    source["source_sentences"][sentence_index][start:end],
                    item, training["max_span_chars"])
                candidates.append({"sentence_index": sentence_index,
                                   "evidence_id": evidence_id, "start": start,
                                   "end": end, "pair_rank": candidate["pair_rank"],
                                   "span_rank": candidate["span_rank"],
                                   "rank_score": candidate["rank_score"],
                                   "selector_probability": candidate["selector_probability"],
                                   "score_above_null": candidate["score_above_null"],
                                   "answer": answer, "phrase": phrase,
                                   "copied_field": slot, "reason": reason})
            raw = first_valid(candidates)
            gated = first_valid(candidates, args.min_selector_prob,
                                args.min_span_score)
            def score(plan):
                if plan is None:
                    return make_prediction(row, None, None, None, "",
                                           training["max_span_chars"])
                return make_prediction(row, plan["sentence_index"],
                                       plan["start"], plan["end"],
                                       plan["phrase"], training["max_span_chars"])
            result = {"id": row["id"], "source": row["source"],
                      "gold_full": row["gold"], "gold_new_span": row["new_span"],
                      "numeric": bool(Counter(re.findall(r"\d+(?:[./–-]\d+)*", row["new_span"])) -
                                      Counter(re.findall(r"\d+(?:[./–-]\d+)*", row["old_span"]))),
                      "v2_forced": prior["v2_forced"],
                      "v2_gated": prior["v2_gated"],
                      "candidates": candidates, "v9_raw": score(raw),
                      "v9_gated": score(gated)}
            temporary = file.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temporary.replace(file)
        results.append(result)
        print(f"V9 EVALUATE {index + 1}/{len(baseline)} "
              f"raw_exact={result['v9_raw']['scores']['full_exact']} "
              f"valid={sum(c['reason'] is None for c in result['candidates'])}",
              flush=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    report = {"role": run["role"], "n": len(results),
              "conditions": {name: summarize(results, name) for name in
                             ("v2_forced", "v2_gated", "v9_raw", "v9_gated")},
              "numeric": {"n": sum(r["numeric"] for r in results),
                          "v2_forced_exact": sum(r["numeric"] and r["v2_forced"]["scores"]["full_exact"]
                                                 for r in results),
                          "v9_raw_exact": sum(r["numeric"] and r["v9_raw"]["scores"]["full_exact"]
                                              for r in results)},
              "candidate_reasons": dict(Counter(c["reason"] or "valid"
                                                for r in results for c in r["candidates"])),
              "copied_valid_candidates": sum(c["reason"] is None and c["copied_field"] is not None
                                             for r in results for c in r["candidates"]),
              "warning": run["warning"]}
    write_json(args.output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
