"""Paired V17 replacement pilot: oracle location and actual V2/V16 candidates."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate import make_prediction, summarize
from span_editor.evaluate_v2 import inference_view
from span_editor.focused_v17 import MODEL, parse_answer, prompt_messages
from span_editor.locator_v16 import positive_reference
from span_editor.v2_data import load


def candidate_pool(v2, v16, limit=4, max_chars=80, first="v2"):
    """Interleave existing ranked lists without seeing development labels."""
    if first not in {"v2", "v16"}:
        raise ValueError("first must be v2 or v16")
    sources = (("v2", v2["candidates"]),
               ("v16", v16["predicted_candidates"]))
    if first == "v16":
        sources = sources[::-1]
    seen, result = set(), []
    for rank in range(max(len(items) for _, items in sources)):
        for origin, items in sources:
            if rank >= len(items):
                continue
            c = items[rank]
            if c["end"] - c["start"] > max_chars:
                continue
            key = (c["sentence_index"], c["start"], c["end"], c["evidence_id"])
            if key not in seen:
                seen.add(key)
                result.append({"origin": origin, **{k: c[k] for k in
                              ("sentence_index", "start", "end", "evidence_id")}})
            if len(result) == limit:
                return result
    return result


def generate(model, tokenizer, source, c, max_input, max_target, torch):
    messages = prompt_messages(source, c["sentence_index"], c["start"],
                               c["end"], c["evidence_id"])
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    ids = tokenizer(prompt, add_special_tokens=False).input_ids
    if len(ids) > max_input:
        return None, "input_too_long"
    batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    batch = {key: value.to(model.device) for key, value in batch.items()}
    with torch.inference_mode():
        out = model.generate(**batch, max_new_tokens=max_target,
                             do_sample=False, pad_token_id=tokenizer.pad_token_id,
                             return_dict_in_generate=True, output_scores=True)
    generated = out.sequences[0, batch["input_ids"].shape[1]:]
    token_logprobs = [torch.log_softmax(scores[0].float(), dim=-1)[token].item()
                      for scores, token in zip(out.scores, generated)]
    mean_logprob = (sum(token_logprobs) / len(token_logprobs)
                    if token_logprobs else None)
    answer = tokenizer.decode(generated,
                              skip_special_tokens=True).strip()
    old = source["source_sentences"][c["sentence_index"]][c["start"]:c["end"]]
    phrase, status = parse_answer(answer, old)
    return {"raw": answer, "phrase": phrase,
            "mean_token_logprob": mean_logprob}, status


def select_confident_trial(trials):
    """Pick a valid generated edit by conditional token likelihood, with stable ties."""
    eligible = [(i, trial) for i, trial in enumerate(trials)
                if trial["status"] == "valid" and trial["answer"]
                and trial["answer"].get("phrase")
                and trial["answer"].get("mean_token_logprob") is not None]
    return (max(eligible, key=lambda item:
                (item[1]["answer"]["mean_token_logprob"], -item[0]))[1]
            if eligible else None)


def run_one(model, tokenizer, row, v2, v16, args, torch):
    source = inference_view(row)
    # Gold fields enter only this explicitly labelled oracle condition.
    empty = lambda: make_prediction(row, None, None, None, None, 80)
    citation = next((i for i in row["reference_ids"] if positive_reference(row, i)), None)
    if citation is None and row["reference_ids"]:
        citation = row["reference_ids"][0]
    oracle = ({"sentence_index": row["edit_index"], "start": row["span_start"],
               "end": row["span_end"], "evidence_id": citation}
              if citation is not None else None)
    if oracle is None:
        oracle_answer, oracle_status, oracle_prediction = None, "no_cited_reference", empty()
    else:
        oracle_answer, oracle_status = generate(
            model, tokenizer, source, oracle, args.max_input_tokens,
            args.max_target_tokens, torch)
        oracle_prediction = (make_prediction(row, oracle["sentence_index"],
                             oracle["start"], oracle["end"], oracle_answer["phrase"], 80)
                             if oracle_answer and oracle_answer["phrase"] else empty())
    candidates = [] if args.oracle_only else candidate_pool(
        v2, v16, args.max_candidates, first=args.candidate_order)
    trials, predicted, selected_origin = [], empty(), None
    for c in candidates:
        answer, status = generate(model, tokenizer, source, c,
                                  args.max_input_tokens, args.max_target_tokens, torch)
        trials.append({**c, "status": status, "answer": answer})
        if answer and answer["phrase"] and selected_origin is None:
            predicted = make_prediction(row, c["sentence_index"], c["start"],
                                        c["end"], answer["phrase"], 80)
            selected_origin = c["origin"]
            if not getattr(args, "evaluate_all", False):
                break
    confident = None
    if getattr(args, "evaluate_all", False):
        best = select_confident_trial(trials)
        confident = (make_prediction(row, best["sentence_index"], best["start"],
                     best["end"], best["answer"]["phrase"], 80)
                     if best else empty())
        # Gold labels are consulted only after both deployable choices are fixed.
        for trial in trials:
            trial["retrospective_full_exact"] = bool(
                trial["answer"] and trial["answer"].get("phrase") and
                make_prediction(row, trial["sentence_index"], trial["start"],
                                trial["end"], trial["answer"]["phrase"], 80)
                ["scores"]["full_exact"])
    result = {"id": row["id"], "v2_forced": v2["v2_forced"],
            "oracle": oracle_prediction, "predicted": predicted,
            "oracle_input": oracle, "oracle_status": oracle_status,
            "oracle_answer": oracle_answer, "trials": trials,
            "candidate_count": len(candidates),
            "selected_origin": selected_origin}
    if confident is not None:
        result["confidence_selected"] = confident
        result["confidence_selected_origin"] = best["origin"] if best else None
    return result


def load_resume_prefix(path, prior, locator, candidate_order, max_candidates):
    """Validate an ordered, complete JSONL prefix before appending new rows."""
    if not path.is_file():
        raise ValueError(f"resume file missing: {path}")
    with path.open(encoding="utf-8") as stream:
        saved = [json.loads(line) for line in stream if line.strip()]
    if len(saved) > len(prior):
        raise ValueError("resume file has more rows than requested")
    for index, result in enumerate(saved):
        if (result.get("id") != prior[index]["id"] or
                result.get("v2_forced", {}).get("full") !=
                prior[index]["v2_forced"]["full"]):
            raise ValueError(f"resume row {index + 1} differs from paired V2 predictions")
        expected = candidate_pool(prior[index], locator[index], max_candidates,
                                  first=candidate_order)
        trials = result.get("trials", [])
        if trials and (not expected or any(
                trials[0].get(key) != expected[0][key] for key in
                ("origin", "sentence_index", "start", "end", "evidence_id"))):
            raise ValueError(f"resume row {index + 1} differs from candidate order")
    return saved


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--v2-predictions", type=Path, required=True)
    ap.add_argument("--v16-predictions", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, help="Omit for untrained Qwen3-8B baseline")
    ap.add_argument("--model", default=MODEL,
                    help="Base model matching the adapter protocol (default: Qwen3-8B)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=20)
    ap.add_argument("--max-candidates", type=int, default=4)
    ap.add_argument("--max-input-tokens", type=int, default=512)
    ap.add_argument("--max-target-tokens", type=int, default=64)
    ap.add_argument("--oracle-only", action="store_true")
    ap.add_argument("--candidate-order", choices=("v2", "v16"), default="v2")
    ap.add_argument("--evaluate-all", action="store_true",
                    help="Generate every candidate and compare first-valid with model likelihood ranking")
    ap.add_argument("--resume", action="store_true",
                    help="Append after an ordered, validated predictions.jsonl prefix")
    args = ap.parse_args()
    if args.evaluate_all and args.resume:
        ap.error("--evaluate-all uses a fresh output directory; resume is not supported")
    if min(args.max_rows, args.max_candidates, args.max_input_tokens,
           args.max_target_tokens) < 1:
        ap.error("limits must be positive")
    if args.adapter:
        protocol_file = args.adapter.parent / "protocol.json"
        if not (args.adapter / "adapter_config.json").is_file() or not protocol_file.is_file():
            ap.error("missing trained V17 adapter or protocol")
        protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
        role = protocol.get("role")
        format_name = {"evidence_bound_short_replacement_v17_pilot": "focused_v17.py",
                       "evidence_bound_short_replacement_v18_pilot": "focused_v18.py",
                       "evidence_bound_short_replacement_v19_pilot": "focused_v19.py",
                       "evidence_bound_model_swap_v20_pilot": "focused_v19.py",
                       "candidate_conditioned_generator_v21_pilot": "focused_v17.py"}.get(role)
        if (format_name is None or
                protocol.get("model") != args.model or
                protocol.get("v2_dev_sha256") != sha256(args.data) or
                protocol.get("format_sha256") != sha256(Path(__file__).with_name(format_name)) or
                (role in {"evidence_bound_short_replacement_v18_pilot",
                          "evidence_bound_short_replacement_v19_pilot",
                          "evidence_bound_model_swap_v20_pilot",
                          "candidate_conditioned_generator_v21_pilot"} and
                 protocol.get("prompt_sha256") != sha256(Path(__file__).with_name("focused_v17.py"))) or
                args.max_input_tokens != protocol["max_input_tokens"] or
                args.max_target_tokens != protocol["max_target_tokens"]):
            ap.error("trained adapter protocol disagrees with evaluation data or format")
    rows = {x["id"]: x for x in load(args.data, "dev")}
    v2 = [json.loads(line) for line in args.v2_predictions.open(encoding="utf-8")
          if line.strip()][:args.max_rows]
    v16 = [json.loads(line) for line in args.v16_predictions.open(encoding="utf-8")
           if line.strip()][:args.max_rows]
    if not v2 or len(v2) != len(v16) or len({x["id"] for x in v2}) != len(v2):
        ap.error("paired predictions missing or duplicated")
    for x, y in zip(v2, v16):
        row = rows.get(x["id"])
        if row is None or x["id"] != y["id"] or x["source"] != row["source"] or x["gold_full"] != row["gold"]:
            ap.error("paired V2/V16 predictions and dev data disagree")
    predictions_path = args.output / "predictions.jsonl"
    if args.resume:
        results = load_resume_prefix(predictions_path, v2, v16,
                                     args.candidate_order, args.max_candidates)
        print(f"V17 RESUME: {len(results)}/{len(v2)} rows verified", flush=True)
    else:
        if predictions_path.exists():
            ap.error("predictions.jsonl already exists; pass --resume to keep completed rows")
        results = []
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    bf16 = torch.cuda.is_bf16_supported()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=quant, device_map={"": 0},
        attn_implementation="sdpa")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("a" if args.resume else "w", encoding="utf-8") as stream:
        for position, (x, y) in enumerate(zip(v2, v16), 1):
            if position <= len(results):
                continue
            result = run_one(model, tokenizer, rows[x["id"]], x, y, args, torch)
            results.append(result)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"V17 {position}/{len(v2)} oracle={result['oracle']['scores']['full_exact']} "
                  f"predicted={result['predicted']['scores']['full_exact']}", flush=True)
    conditions = (("v2_forced", "oracle") if args.oracle_only else
                  ("v2_forced", "oracle", "predicted"))
    if args.evaluate_all and not args.oracle_only:
        conditions += ("confidence_selected",)
    summary = {"role": "seen_paired_v17_generator_pilot",
               "n": len(results), "model": args.model, "trained": bool(args.adapter),
               "candidate_order": args.candidate_order,
               "conditions": {k: summarize(results, k) for k in conditions},
               "oracle_statuses": dict(Counter(x["oracle_status"] for x in results)),
               "trial_statuses": dict(Counter(t["status"] for x in results for t in x["trials"])),
               "candidate_pool_count": sum(x["candidate_count"] for x in results),
               "evaluated_candidate_count": sum(len(x["trials"]) for x in results),
               "selected_origins": dict(Counter(x["selected_origin"] or "none" for x in results)),
               "warning": "Oracle uses gold location/citation. Inspected silver development; human support review remains necessary."}
    if args.evaluate_all and not args.oracle_only:
        summary["confidence_selected_origins"] = dict(Counter(
            x["confidence_selected_origin"] or "none" for x in results))
        summary["retrospective_candidate_exact_upper_bound"] = sum(
            any(t["retrospective_full_exact"] for t in x["trials"])
            for x in results)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
