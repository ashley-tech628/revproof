"""Compare multi-span plans with v4 on the same previously inspected pairs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256, write_json
from span_editor.evaluate import generate
from span_editor.evaluate_v4 import inference_view, prediction, summarize
from span_editor.v4_data import load
from span_editor.v4_plan import build_plan, validate_edit
from span_editor.v6_plan import parse_plan, plan_prompt
from span_editor.verifier_v5 import candidate_old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--candidate-predictions", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    training_protocol_file = args.adapter.parent / "protocol.json"
    if not training_protocol_file.is_file() or not (args.adapter / "adapter_config.json").is_file():
        parser.error("missing v6 training protocol or adapter")
    training = json.loads(training_protocol_file.read_text(encoding="utf-8"))
    if (training.get("role") != "crossfit_multi_span_sentence_editor_v6" or
            training["dev_sha256"] != sha256(args.data) or
            training["plan_code_sha256"] != sha256(
                Path(__file__).with_name("v6_plan.py"))):
        parser.error("v6 training/data/code mismatch")
    prior_summary = json.loads((args.candidate_predictions.parent / "summary.json").read_text(
        encoding="utf-8"))
    if (prior_summary.get("role") != "seen_dev_v4_checkpoint_diagnostic" or
            prior_summary["dev_sha256"] != sha256(args.data)):
        parser.error("first v6 comparison requires saved seen-v4 candidate pairs")
    earlier = [json.loads(line) for line in args.candidate_predictions.open(encoding="utf-8")
               if line.strip()]
    by_id = {row["id"]: row for row in load(args.data, "dev")}
    if len(earlier) != len({row["id"] for row in earlier}) or any(
            row["id"] not in by_id or row["source"] != by_id[row["id"]]["source"]
            for row in earlier):
        parser.error("saved v4 predictions do not match development rows")
    protocol = {"role": "seen_v6_multispan_checkpoint_diagnostic",
                "data_sha256": sha256(args.data),
                "candidate_predictions_sha256": sha256(args.candidate_predictions),
                "training_protocol_sha256": sha256(training_protocol_file),
                "ids": [row["id"] for row in earlier],
                "warning": "Previously inspected silver labels, not a fresh evaluation."}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        parser.error("existing output uses a different evaluation protocol")
    write_json(protocol_file, protocol)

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
    base = AutoModelForSeq2SeqLM.from_pretrained(
        training["model"], quantization_config=quant, device_map="auto")
    editor = PeftModel.from_pretrained(base, str(args.adapter)).eval()
    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    results = []
    for n, prior in enumerate(earlier, 1):
        file = completed / f"{n - 1:04d}.json"
        if file.is_file():
            row_result = json.loads(file.read_text(encoding="utf-8"))
            if row_result["id"] != prior["id"]:
                raise ValueError("completed row ID mismatch")
            results.append(row_result)
            continue
        gold = by_id[prior["id"]]
        source = inference_view(gold)
        candidates = []
        grouped = {}
        for pair in prior["ranked_pairs"]:
            grouped.setdefault(pair["sentence_index"], []).append(pair)
        for sentence_index, ranked_pairs in grouped.items():
            evidence_ids = list(dict.fromkeys(
                pair["evidence_id"] for pair in ranked_pairs))[:training["max_evidence"]]
            old = source["source_sentences"][sentence_index]
            answer = generate(editor, tokenizer,
                              plan_prompt(source, sentence_index, evidence_ids),
                              training["max_input_length"],
                              training["max_target_length"], torch)
            edit_plan, new, checks = parse_plan(
                answer or "", old, evidence_ids, training["max_edits"])
            evidence_id = edit_plan["evidence_id"] if edit_plan else evidence_ids[0]
            if edit_plan:
                checks += validate_edit(old, new, source["evidence_items"][evidence_id])
            plan = build_plan(source, sentence_index, evidence_id, new, checks) if edit_plan else None
            selected_pair = next(pair for pair in ranked_pairs if pair["evidence_id"] == evidence_id)
            candidates.append({"pair": selected_pair, "visible_evidence_ids": evidence_ids,
                               "answer": answer,
                               "edit_plan": edit_plan, "plan": plan,
                               "checks": checks})
        raw = next((c["plan"] for c in candidates if c["plan"]), None)
        verified = next((c["plan"] for c in candidates if c["plan"] and not c["checks"]), None)
        revised_v4 = next((c["plan"] for c in prior["candidates"]
                           if c["plan"] and not validate_edit(
                               candidate_old(c["plan"]), c["plan"]["new_sentence"],
                               c["plan"]["evidence"])), None)
        row_result = {"id": gold["id"], "source": gold["source"],
                      "gold_full": gold["gold"], "gold_replacement": gold["replacement"],
                      "gold_sentence_index": gold["edit_index"],
                      "gold_new_numbers": gold["new_numbers"],
                      "candidates": candidates, "v6_raw": prediction(gold, raw),
                      "v6_verified": prediction(gold, verified),
                      "v4_archived": prior["v4_verified"],
                      "v4_rechecked": prediction(gold, revised_v4)}
        temp = file.with_suffix(".json.tmp")
        temp.write_text(json.dumps(row_result, ensure_ascii=False), encoding="utf-8")
        temp.replace(file)
        results.append(row_result)
        print(f"V6 EVALUATE: {n}/{len(earlier)}, valid={sum(bool(c['plan']) for c in candidates)}, "
              f"verified={verified is not None}", flush=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"role": protocol["role"], "n": len(results),
              "conditions": {name: summarize(results, name) for name in
                             ("v4_archived", "v4_rechecked", "v6_raw", "v6_verified")},
              "candidate_exact_upper_bound": sum(any(
                  c["plan"] and c["plan"]["sentence_index"] == row["gold_sentence_index"]
                  and c["plan"]["new_sentence"] == row["gold_replacement"]
                  for c in row["candidates"]) for row in results),
              "numeric_exact": sum(bool(row["gold_new_numbers"]) and
                                   row["v6_verified"]["scores"]["full_exact"]
                                   for row in results),
              "numeric_n": sum(bool(row["gold_new_numbers"]) for row in results),
              "rejections": dict(Counter(check for row in results
                                         for c in row["candidates"] for check in c["checks"])),
              "warning": "Seen silver exact is not factual support; audit edits before any frozen evaluation."}
    write_json(args.output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
