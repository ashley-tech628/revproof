"""Paired V10 sentence-editor diagnostic on saved V2 evidence predictions."""

import argparse
from collections import Counter
import json
from pathlib import Path

from evaluate_fruit_gate import lcs_f1
from fruit_local import collapse
from span_editor.common import write_json
from span_editor.evaluate import edit_content_f1, generate, summarize
from span_editor.evaluate_v2 import inference_view
from span_editor.full_edits_v10 import prompt, sha256
from span_editor.v2_data import load
from span_editor.v4_plan import _NUMBER, validate_edit


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def candidate_pairs(saved, limit):
    seen = set()
    result = []
    for pair in saved["ranked_pairs"]:
        key = (pair["sentence_index"], pair["evidence_id"])
        if key not in seen:
            result.append(pair)
            seen.add(key)
        if len(result) == limit:
            break
    return result


def evidence_for_pair(source, pairs, pair, mode):
    """Build a prompt from predicted evidence only, never silver references."""
    item = source["evidence_items"][pair["evidence_id"]]
    evidence = [item]
    if mode == "paired":
        other = next((p["evidence_id"] for p in pairs
                      if p["sentence_index"] == pair["sentence_index"] and
                      p["evidence_id"] != pair["evidence_id"]), None)
        if other is not None:
            evidence.append(source["evidence_items"][other])
    elif mode != "single":
        raise ValueError("unknown evidence mode")
    return evidence


def prediction(row, sentence_index, replacement):
    if sentence_index is None or replacement is None:
        full = row["source"]
        replacement = row["old"]
    else:
        sentences = row["source_sentences"].copy()
        sentences[sentence_index] = collapse(replacement)
        full = collapse(" ".join(sentences))
    correct_sentence = sentence_index == row["edit_index"]
    return {"sentence_index": sentence_index, "replacement": replacement,
            "full": full, "scores": {
                "full_exact": full == row["gold"],
                "replacement_exact": correct_sentence and replacement == row["replacement"],
                "changed": full != row["source"],
                "replacement_lcs_f1": lcs_f1(replacement, row["replacement"])
                if correct_sentence or sentence_index is None else 0.0,
                "edit_content_f1": edit_content_f1(row["source"], full, row["gold"])}}


def evaluate(rows, saved, model, tokenizer, max_pairs, max_input, max_target,
             torch, evidence_mode):
    results = []
    for n, prior in enumerate(saved, 1):
        row = rows[prior["id"]]
        source = inference_view(row)
        pairs = candidate_pairs(prior, max_pairs)
        candidates = []
        for rank, pair in enumerate(pairs):
            sentence_index = pair["sentence_index"]
            evidence_id = pair["evidence_id"]
            if not (0 <= sentence_index < len(source["source_sentences"]) and
                    0 <= evidence_id < len(source["evidence_items"])):
                raise ValueError("saved V2 pair points outside inference input")
            evidence = evidence_for_pair(source, pairs, pair, evidence_mode)
            question = prompt(source["source_sentences"], sentence_index, evidence)
            answer = generate(model, tokenizer, question, max_input, max_target, torch)
            old = source["source_sentences"][sentence_index]
            checks = (["over_input_limit"] if answer is None else
                      validate_edit(old, answer, " ".join(evidence)))
            candidates.append({"rank": rank, "sentence_index": sentence_index,
                               "evidence_id": evidence_id,
                               "evidence_count": len(evidence),
                               "selector_probability": pair["selector_probability"],
                               "answer": answer, "checks": checks,
                               "full_exact": prediction(row, sentence_index, answer)["scores"]["full_exact"]
                               if answer else False})
        raw = next((c for c in candidates if c["answer"]), None)
        verified = next((c for c in candidates if c["answer"] and not c["checks"]), None)
        result = {"id": row["id"], "source": row["source"],
                  "gold_full": row["gold"],
                  "numeric": bool(set(_NUMBER.findall(row["replacement"])) -
                                  set(_NUMBER.findall(row["old"]))),
                  "v2_forced": prior["v2_forced"], "v2_gated": prior["v2_gated"],
                  "candidates": candidates,
                  "v10_raw": prediction(row, raw["sentence_index"], raw["answer"])
                  if raw else prediction(row, None, None),
                  "v10_verified": prediction(row, verified["sentence_index"],
                                             verified["answer"])
                  if verified else prediction(row, None, None)}
        results.append(result)
        print(f"V10 EVALUATE {n}/{len(saved)} raw_exact={result['v10_raw']['scores']['full_exact']} "
              f"valid={sum(not c['checks'] for c in candidates)}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--v2-predictions", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=20)
    ap.add_argument("--max-pairs", type=int, default=4)
    ap.add_argument("--evidence-mode", choices=("paired", "single"),
                    default="paired")
    args = ap.parse_args()
    if min(args.max_rows, args.max_pairs) < 1:
        ap.error("invalid evaluation limits")
    protocol_path = args.adapter.parent / "protocol.json"
    if not protocol_path.is_file() or not (args.adapter / "adapter_config.json").is_file():
        ap.error("missing V10 protocol or adapter")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("role") != "fruit_multi_edit_sentence_editor_v10":
        ap.error("adapter does not belong to V10")
    gold_rows = {row["id"]: row for row in load(args.data, "dev")}
    saved = list(read_jsonl(args.v2_predictions))[:args.max_rows]
    if not saved or len({x["id"] for x in saved}) != len(saved):
        ap.error("missing or duplicate V2 predictions")
    for item in saved:
        row = gold_rows.get(item["id"])
        if row is None or item["source"] != row["source"] or item["gold_full"] != row["gold"]:
            ap.error("V2 predictions and development rows do not match")
    run = {"role": "seen_paired_v10_full_data_diagnostic",
           "ids": [item["id"] for item in saved], "max_pairs": args.max_pairs,
           "evidence_mode": args.evidence_mode,
           "data_sha256": sha256(args.data),
           "v2_predictions_sha256": sha256(args.v2_predictions),
           "training_protocol_sha256": sha256(protocol_path),
           "warning": "Seen silver development slice; no claim of factual support."}
    args.output.mkdir(parents=True, exist_ok=True)
    run_path = args.output / "evaluation_protocol.json"
    if run_path.is_file() and json.loads(run_path.read_text(encoding="utf-8")) != run:
        ap.error("evaluation output belongs to a different protocol")
    write_json(run_path, run)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    tokenizer = AutoTokenizer.from_pretrained(protocol["model"])
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    base = AutoModelForSeq2SeqLM.from_pretrained(protocol["model"],
                                                 quantization_config=quant,
                                                 device_map="auto")
    model = PeftModel.from_pretrained(base, str(args.adapter)).eval()
    results = evaluate(gold_rows, saved, model, tokenizer, args.max_pairs,
                       protocol["max_input_length"], protocol["max_target_length"],
                       torch, args.evidence_mode)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as output:
        for item in results:
            output.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = {"role": run["role"], "n": len(results),
               "evidence_mode": args.evidence_mode,
               "conditions": {name: summarize(results, name) for name in
                              ("v2_forced", "v2_gated", "v10_raw", "v10_verified")},
               "candidate_exact_upper_bound": sum(any(c["full_exact"] for c in r["candidates"])
                                                  for r in results),
               "numeric": {"n": sum(r["numeric"] for r in results),
                           "v10_raw_exact": sum(r["numeric"] and
                                                r["v10_raw"]["scores"]["full_exact"]
                                                for r in results)},
               "rejections": dict(Counter(reason for r in results
                                          for c in r["candidates"] for reason in c["checks"])),
               "warning": run["warning"]}
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
