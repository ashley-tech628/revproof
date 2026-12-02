"""Diagnose V7's tagger, infiller, and verifier on saved seen V4 pairs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256, write_json
from span_editor.evaluate_v4 import inference_view, prediction, summarize
from span_editor.tagger_v7 import encode_pair, predicted_spans
from span_editor.v4_data import load
from span_editor.v4_plan import build_plan, validate_edit
from span_editor.v7_data import gold_spans
from span_editor.v7_mask import apply_infills, infill_prompt, parse_infills
from span_editor.verifier_v5 import candidate_old


def predict_spans(model, tokenizer, old, evidence, torch, max_length,
                  threshold, max_spans):
    encoded = encode_pair(tokenizer, old, evidence, max_length)
    if encoded is None:
        return [], "tagger_input_too_long"
    fields, offsets, source = encoded
    inputs = {key: torch.tensor([fields[key]], device=next(model.parameters()).device)
              for key in ("input_ids", "attention_mask") if key in fields}
    with torch.inference_mode():
        logits = model(**inputs).logits[0]
    spans = predicted_spans(logits, offsets, source, threshold, max_spans)
    return spans, None if spans else "tagger_no_valid_spans"


def fill(model, tokenizer, old, evidence, spans, torch,
         max_input_length, max_target_length):
    prompt = infill_prompt(old, evidence, spans)
    encoded = tokenizer(prompt, add_special_tokens=True, truncation=False)
    if len(encoded["input_ids"]) > max_input_length:
        return None, None, ["infiller_input_too_long"]
    inputs = {key: torch.tensor([encoded[key]], device=next(model.parameters()).device)
              for key in ("input_ids", "attention_mask") if key in encoded}
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_target_length,
                                do_sample=False, num_beams=1)
    answer = tokenizer.decode(output[0], skip_special_tokens=False,
                              clean_up_tokenization_spaces=False)
    try:
        replacements = parse_infills(answer, len(spans))
        revised = apply_infills(old, spans, replacements)
    except ValueError:
        return answer, None, ["invalid_infill_format"]
    return answer, revised, validate_edit(old, revised, evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--candidate-predictions", type=Path, required=True)
    parser.add_argument("--tagger", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--oracle-diagnostic", action="store_true")
    args = parser.parse_args()
    if args.threshold is None:
        calibration_path = args.tagger.parent / "calibration.json"
        args.threshold = (json.loads(calibration_path.read_text(encoding="utf-8"))[
            "selected_threshold"] if calibration_path.is_file() else 0.5)
    if not 0 < args.threshold < 1:
        parser.error("threshold must be between 0 and 1")
    tagger_file = args.tagger.parent / "protocol.json"
    infiller_file = args.adapter.parent / "protocol.json"
    tagger_protocol = json.loads(tagger_file.read_text(encoding="utf-8"))
    infiller_protocol = json.loads(infiller_file.read_text(encoding="utf-8"))
    digest = sha256(args.data)
    if (tagger_protocol.get("role") != "v7_multispan_evidence_tagger" or
            infiller_protocol.get("role") != "v7_multispan_evidence_infiller" or
            tagger_protocol["dev_sha256"] != digest or
            infiller_protocol["dev_sha256"] != digest or
            tagger_protocol["oof_sha256"] != infiller_protocol["oof_sha256"] or
            tagger_protocol["model"] != infiller_protocol["span_model"] or
            tagger_protocol["mask_code_sha256"] != sha256(
                Path(__file__).with_name("v7_mask.py")) or
            infiller_protocol["mask_code_sha256"] != sha256(
                Path(__file__).with_name("v7_mask.py")) or
            tagger_protocol["tagger_code_sha256"] != sha256(
                Path(__file__).with_name("tagger_v7.py"))):
        parser.error("V7 model/data/crossfit mismatch")
    prior_summary = json.loads((args.candidate_predictions.parent / "summary.json").read_text(
        encoding="utf-8"))
    if (prior_summary.get("role") != "seen_dev_v4_checkpoint_diagnostic" or
            prior_summary["dev_sha256"] != digest):
        parser.error("V7 pilot requires saved seen V4 candidates")
    earlier = [json.loads(line) for line in args.candidate_predictions.open(encoding="utf-8")
               if line.strip()]
    by_id = {row["id"]: row for row in load(args.data, "dev")}
    if len(earlier) != len({r["id"] for r in earlier}) or any(
            prior["id"] not in by_id or prior["source"] != by_id[prior["id"]]["source"]
            for prior in earlier):
        parser.error("saved candidates do not match the development set")
    protocol = {"role": "seen_v7_multispan_diagnostic", "data_sha256": digest,
                "candidate_predictions_sha256": sha256(args.candidate_predictions),
                "tagger_protocol_sha256": sha256(tagger_file),
                "infiller_protocol_sha256": sha256(infiller_file),
                "threshold": args.threshold, "oracle_diagnostic": args.oracle_diagnostic,
                "ids": [row["id"] for row in earlier],
                "warning": "Previously inspected silver labels; oracle uses gold locations."}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        parser.error("output has a different evaluation protocol")
    write_json(path, protocol)
    import torch
    from peft import PeftModel
    from transformers import (AutoModelForSeq2SeqLM,
                              AutoModelForTokenClassification,
                              AutoTokenizer, BitsAndBytesConfig)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    tagger_tokenizer = AutoTokenizer.from_pretrained(args.tagger)
    tagger = AutoModelForTokenClassification.from_pretrained(args.tagger).eval().to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(infiller_protocol["model"])
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    base = AutoModelForSeq2SeqLM.from_pretrained(
        infiller_protocol["model"], quantization_config=quant, device_map="auto")
    infiller = PeftModel.from_pretrained(base, str(args.adapter)).eval()
    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    results = []
    for n, prior in enumerate(earlier, 1):
        file = completed / f"{n - 1:04d}.json"
        if file.is_file():
            row_result = json.loads(file.read_text(encoding="utf-8"))
            if row_result["id"] != prior["id"]:
                raise ValueError("completed ID mismatch")
            results.append(row_result)
            continue
        gold = by_id[prior["id"]]
        source = inference_view(gold)
        candidates, raw, verified = [], None, None
        for pair in prior["ranked_pairs"]:
            sentence_index, evidence_id = pair["sentence_index"], pair["evidence_id"]
            old = source["source_sentences"][sentence_index]
            evidence = source["evidence_items"][evidence_id]
            spans, tagger_issue = predict_spans(
                tagger, tagger_tokenizer, old, evidence, torch,
                tagger_protocol["max_length"], args.threshold,
                tagger_protocol["max_spans"])
            answer, revised, checks = (None, None, [tagger_issue]) if tagger_issue else fill(
                infiller, tokenizer, old, evidence, spans, torch,
                infiller_protocol["max_input_length"],
                infiller_protocol["max_target_length"])
            plan = build_plan(source, sentence_index, evidence_id, revised, checks) if revised else None
            candidates.append({"pair": pair, "spans": spans, "answer": answer,
                               "plan": plan, "checks": checks})
            if plan and raw is None:
                raw = plan
            if plan and not checks and verified is None:
                verified = plan
        revised_v4 = next((c["plan"] for c in prior["candidates"]
                           if c["plan"] and not validate_edit(
                               candidate_old(c["plan"]), c["plan"]["new_sentence"],
                               c["plan"]["evidence"])), None)
        row_result = {"id": gold["id"], "source": gold["source"],
                      "gold_full": gold["gold"],
                      "gold_replacement": gold["replacement"],
                      "gold_sentence_index": gold["edit_index"],
                      "gold_new_numbers": gold["new_numbers"],
                      "candidates": candidates,
                      "v7_raw": prediction(gold, raw),
                      "v7_verified": prediction(gold, verified),
                      "v4_rechecked": prediction(gold, revised_v4)}
        if args.oracle_diagnostic:
            refs = [p for p in prior["ranked_pairs"]
                    if p["sentence_index"] == gold["edit_index"] and
                    p["evidence_id"] in gold["reference_ids"]]
            oracle = {"reachable": bool(refs), "spans": [], "answer": None,
                      "checks": ["oracle_pair_unavailable"]}
            if refs:
                try:
                    gold_masks = gold_spans(gold, tagger_tokenizer,
                                            tagger_protocol["max_spans"])
                    bounds = [(a, b) for a, b, _ in gold_masks]
                    ref_id = refs[0]["evidence_id"]
                    answer, revised, checks = fill(
                        infiller, tokenizer, gold["old"],
                        gold["evidence_items"][ref_id], bounds, torch,
                        infiller_protocol["max_input_length"],
                        infiller_protocol["max_target_length"])
                    oracle = {"reachable": True, "spans": bounds,
                              "answer": answer, "checks": checks}
                    plan = build_plan(source, gold["edit_index"], ref_id,
                                      revised, checks) if revised else None
                    row_result["oracle_pred"] = prediction(gold, plan)
                except ValueError:
                    oracle["checks"] = ["oracle_mask_unrepresentable"]
            row_result["oracle_diagnostic"] = oracle
        temp = file.with_suffix(".json.tmp")
        temp.write_text(json.dumps(row_result, ensure_ascii=False), encoding="utf-8")
        temp.replace(file)
        results.append(row_result)
        print(f"V7 EVALUATE: {n}/{len(earlier)}, spans="
              f"{sum(bool(c['spans']) for c in candidates)}, "
              f"verified={verified is not None}", flush=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"role": protocol["role"], "n": len(results),
               "conditions": {name: summarize(results, name) for name in
                              ("v4_rechecked", "v7_raw", "v7_verified")},
               "candidate_exact_upper_bound": sum(any(
                   c["plan"] and c["plan"]["sentence_index"] == row["gold_sentence_index"]
                   and c["plan"]["new_sentence"] == row["gold_replacement"]
                   for c in row["candidates"]) for row in results),
               "numeric_n": sum(bool(r["gold_new_numbers"]) for r in results),
               "numeric_verified_exact": sum(bool(r["gold_new_numbers"]) and
                   r["v7_verified"]["scores"]["full_exact"] for r in results),
               "rejections": dict(Counter(check for row in results
                   for candidate in row["candidates"] for check in candidate["checks"])),
               "warning": "Seen silver exact and surface checks do not establish factual support."}
    if args.oracle_diagnostic:
        summary["oracle_reachable"] = sum(r["oracle_diagnostic"]["reachable"]
                                          for r in results)
        summary["oracle_full_exact"] = sum(r.get("oracle_pred", {}).get(
            "scores", {}).get("full_exact", False) for r in results)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
