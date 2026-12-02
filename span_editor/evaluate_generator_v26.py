"""Run the trained Qwen3-14B editor on frozen, less-inspected articles."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate import make_prediction, summarize
from span_editor.evaluate_focused_v17 import candidate_pool, generate
from span_editor.evaluate_v2 import inference_view
from span_editor.locator_v16 import positive_reference
from span_editor.probe_candidates_v24 import inspect, summarize as coverage_summary
from span_editor.probe_locator_v16 import locate_pairs
from span_editor.validate_locator_v25 import (locator_protocol,
                                               select_frozen_rows,
                                               v2_candidates)


def checked_adapter(adapter, data):
    file = adapter.parent / "protocol.json"
    if not (adapter / "adapter_config.json").is_file() or not file.is_file():
        raise ValueError("trained V21 Qwen3-14B adapter and protocol are required")
    p = json.loads(file.read_text(encoding="utf-8"))
    format_file = Path(__file__).with_name("focused_v17.py")
    if (p.get("role") != "candidate_conditioned_generator_v21_pilot" or
            p.get("model") != "Qwen/Qwen3-14B" or
            p.get("v2_dev_sha256") != sha256(data) or
            p.get("format_sha256") != sha256(format_file) or
            p.get("prompt_sha256") != sha256(format_file)):
        raise ValueError("adapter protocol disagrees with the frozen evaluation")
    return p


def checkpoint_file(directory, stem):
    for name in (stem + ".safetensors", stem + ".bin"):
        path = directory / name
        if path.is_file():
            return path
    raise ValueError(f"missing checkpoint weights: {directory}")


def evaluate_row(row, models, toks, lengths, generator, gen_tok,
                 generator_protocol, torch, budget):
    source = inference_view(row)
    pairs, v2 = v2_candidates(models["selector"], toks["selector"],
                              models["v2"], toks["v2"], source, torch,
                              lengths["selector"], lengths["v2"])
    pair_ids = list(dict.fromkeys((p["sentence_index"], p["evidence_id"])
                                  for p in pairs))
    spans = locate_pairs(models["span"], toks["span"], source, pair_ids, torch,
                       max_length=lengths["span"], spans_per_pair=8,
                       max_candidates=16, max_span_chars=80)
    candidates = candidate_pool({"candidates": v2},
                                {"predicted_candidates": spans}, budget, first="v2")
    coverage = inspect(row, candidates)
    empty = lambda: make_prediction(row, None, None, None, None, 80)
    citation = next((i for i in row["reference_ids"]
                     if positive_reference(row, i)), None)
    if citation is None and row["reference_ids"]:
        citation = row["reference_ids"][0]
    oracle_input = ({"sentence_index": row["edit_index"],
                     "start": row["span_start"], "end": row["span_end"],
                     "evidence_id": citation} if citation is not None else None)
    max_input = generator_protocol["max_input_tokens"]
    max_target = generator_protocol["max_target_tokens"]
    oracle_answer, oracle_status, oracle = None, "no_cited_reference", empty()
    if oracle_input is not None:
        oracle_answer, oracle_status = generate(
            generator, gen_tok, source, oracle_input,
            max_input, max_target, torch)
        if oracle_answer and oracle_answer["phrase"]:
            oracle = make_prediction(row, oracle_input["sentence_index"],
                                     oracle_input["start"], oracle_input["end"],
                                     oracle_answer["phrase"], 80)
    predicted, selected, trials = empty(), None, []
    for candidate in candidates:
        answer, status = generate(generator, gen_tok, source, candidate,
                                  max_input, max_target, torch)
        trials.append({**candidate, "status": status, "answer": answer})
        if answer and answer["phrase"]:
            predicted = make_prediction(row, candidate["sentence_index"],
                                        candidate["start"], candidate["end"],
                                        answer["phrase"], 80)
            selected = candidate
            break
    return {"id": row["id"], "source": row["source"], "gold": row["gold"],
            "old_sentence": row["old"], "silver_replacement": row["replacement"],
            "coverage": coverage, "oracle": oracle, "predicted": predicted,
            "oracle_input": oracle_input, "oracle_status": oracle_status,
            "oracle_answer": oracle_answer, "selected_candidate": selected,
            "candidate_count": len(candidates), "trials": trials}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "split", "inspected_predictions", "selector",
                "v2_locator", "span_locator", "adapter", "output"):
        ap.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--max-candidates", type=int, default=8)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if args.max_candidates != 8:
        ap.error("this frozen run uses exactly eight candidate proposals")
    try:
        rows = select_frozen_rows(args.data, args.split,
                                  args.inspected_predictions)
        generator_protocol = checked_adapter(args.adapter, args.data)
        dev_hash = sha256(args.data)
        dirs = {"selector": args.selector, "v2": args.v2_locator,
                "span": args.span_locator}
        protocols = {
            "selector": locator_protocol(args.selector,
                "reference_supervised_sentence_evidence_selector", dev_hash),
            "v2": locator_protocol(args.v2_locator,
                "evidence_item_span_locator_v2", dev_hash)}
        span_file = args.span_locator.parent / "protocol.json"
        if not span_file.is_file():
            raise ValueError("span locator protocol is missing")
        span_role = json.loads(span_file.read_text(encoding="utf-8")).get("role")
        if span_role not in {"expanded_evidence_span_locator_v16_pilot",
                             "matched_short_evidence_span_locator_v25"}:
            raise ValueError("unsupported span locator role")
        protocols["span"] = locator_protocol(args.span_locator, span_role, dev_hash)
        adapter_weights = checkpoint_file(args.adapter, "adapter_model")
        model_weights = {name: checkpoint_file(path, "model")
                         for name, path in dirs.items()}
    except ValueError as error:
        ap.error(str(error))
    protocol = {"role": "frozen_development_qwen14_v21_validation300",
                "ids": [row["id"] for row in rows],
                "span_locator_role": span_role,
                "split_sha256": sha256(args.split),
                "inspected_predictions_sha256": sha256(args.inspected_predictions),
                "generator_protocol_sha256": sha256(args.adapter.parent / "protocol.json"),
                "adapter_weights_sha256": sha256(adapter_weights),
                "locator_protocol_sha256": {name: sha256(path.parent / "protocol.json")
                                            for name, path in dirs.items()},
                "locator_weights_sha256": {name: sha256(path)
                                           for name, path in model_weights.items()},
                "candidate_budget": 8}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        ap.error("output directory has a different frozen protocol")
    protocol_file.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"Frozen validation: {len(rows)} articles; budget=8; adapter={args.adapter}", flush=True)
    if args.prepare_only:
        return
    row_dir = args.output / "completed_rows"
    row_dir.mkdir(exist_ok=True)
    remaining = [i for i in range(len(rows)) if not (row_dir / f"{i:04d}.json").is_file()]
    if remaining:
        import torch
        from peft import PeftModel
        from transformers import (AutoModelForCausalLM,
                                  AutoModelForQuestionAnswering,
                                  AutoModelForSequenceClassification,
                                  AutoTokenizer, BitsAndBytesConfig)
        if not torch.cuda.is_available():
            ap.error("CUDA GPU required")
        toks, models = {}, {}
        for name, path in dirs.items():
            toks[name] = AutoTokenizer.from_pretrained(path, use_fast=True)
            cls = (AutoModelForSequenceClassification if name == "selector"
                   else AutoModelForQuestionAnswering)
            models[name] = cls.from_pretrained(path).cuda().eval()
        lengths = {name: p["max_length"] for name, p in protocols.items()}
        model_name = generator_protocol["model"]
        gen_tok = AutoTokenizer.from_pretrained(model_name)
        if gen_tok.pad_token_id is None:
            gen_tok.pad_token = gen_tok.eos_token
        gen_tok.padding_side = "left"
        bf16 = torch.cuda.is_bf16_supported()
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=(torch.bfloat16 if bf16
                                                            else torch.float16))
        base = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=quant, device_map={"": 0},
            attn_implementation="sdpa")
        generator = PeftModel.from_pretrained(base, args.adapter).eval()
        for i in remaining:
            result = evaluate_row(rows[i], models, toks, lengths, generator,
                                  gen_tok, generator_protocol, torch, 8)
            temporary = row_dir / f"{i:04d}.json.tmp"
            temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temporary.replace(row_dir / f"{i:04d}.json")
            print(f"QWEN FROZEN {i + 1}/{len(rows)} "
                  f"oracle={result['oracle']['scores']['full_exact']} "
                  f"predicted={result['predicted']['scores']['full_exact']}", flush=True)
    saved = []
    for i, row in enumerate(rows):
        item = json.loads((row_dir / f"{i:04d}.json").read_text(encoding="utf-8"))
        if item["id"] != row["id"]:
            ap.error("completed row has the wrong article ID")
        saved.append(item)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for item in saved:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    coverage = coverage_summary([x["coverage"] for x in saved])
    summary = {"role": protocol["role"], "n": len(saved),
               "conditions": {name: summarize(saved, name)
                              for name in ("oracle", "predicted")},
               "candidate_coverage": coverage,
               "oracle_statuses": dict(Counter(x["oracle_status"] for x in saved)),
               "trial_statuses": dict(Counter(t["status"] for x in saved
                                              for t in x["trials"])),
               "warning": "Frozen, less-inspected development data; silver exact match is not factual support or a final test score."}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
