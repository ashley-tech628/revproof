"""Generate two independent edits, then choose one using evidence and context."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate import make_prediction, summarize
from span_editor.evaluate_qwen14_span import (MODEL, boundary_checks,
                                               candidate_view, format_evidence,
                                               parse_answer, proposed_prediction)
from span_editor.evaluate_v2 import inference_view
from span_editor.focused_v13 import focused_messages
from span_editor.v2_data import load


def parse_choice(raw, valid_indices):
    try:
        answer = json.loads(raw.strip())
    except (TypeError, json.JSONDecodeError):
        try:
            answer = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
        except (AttributeError, ValueError, json.JSONDecodeError):
            return None, "invalid_json"
    if not isinstance(answer, dict) or "candidate" not in answer:
        return None, "invalid_format"
    choice = answer["candidate"]
    if choice is None:
        return None, "abstained"
    if type(choice) is not int or choice not in valid_indices:
        return None, "invalid_candidate"
    return choice, "valid"


def judge_messages(row, views, proposals):
    """The prompt only contains old text, evidence and generated proposals."""
    blocks = []
    for index, proposal in enumerate(proposals):
        if proposal is None:
            continue
        view = views[index]
        evidence = "\n".join(
            f"[{identifier}] {format_evidence(row['evidence_items'][identifier])}"
            for identifier in view["evidence_ids"])
        blocks.append(
            f"Candidate {index}\nOld sentence: {view['left']}{view['old_span']}{view['right']}"
            f"\nOld span: {view['old_span']}\nProposed sentence: {proposal['replacement']}"
            f"\nEvidence:\n{evidence}")
    system = (
        "You are choosing one evidence-grounded factual correction to an article. "
        "For each proposal, check that the changed fact concerns the old span, "
        "the table row and its column headings support the new entity or value, "
        "and the proposal preserves the old sentence's other facts and relations. "
        "Select the most complete supported correction. A fluent but unsupported "
        "rewrite is not a correction. If none is supported, select null. "
        "Return exactly one JSON object: {\"candidate\": integer_or_null}."
    )
    return [{"role": "system", "content": system},
            {"role": "user", "content": "Old article:\n" + row["source"]
             + "\n\nProposals:\n\n" + "\n\n".join(blocks)}]


def exact_splice_reachable(row, view):
    """Gold-label diagnostic only; never passed to generation or ranking."""
    sentence = view["left"] + view["old_span"] + view["right"]
    start = 0
    while True:
        position = row["source"].find(sentence, start)
        if position < 0:
            return False
        prefix = row["source"][:position] + view["left"]
        suffix = view["right"] + row["source"][position + len(sentence):]
        if row["gold"].startswith(prefix) and row["gold"].endswith(suffix):
            return True
        start = position + 1


def generate(model, tokenizer, messages, max_input, max_new):
    import torch
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    tokens = tokenizer(rendered, return_tensors="pt", truncation=False)
    length = tokens["input_ids"].shape[-1]
    if length > max_input:
        return "", "input_too_long", length
    tokens = {key: value.to(model.device) for key, value in tokens.items()}
    with torch.inference_mode():
        result = model.generate(**tokens, do_sample=False,
                                max_new_tokens=max_new,
                                pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(result[0][length:], skip_special_tokens=True), "generated", length


def proposals_from_attempts(row, views, attempts, max_chars):
    proposals = []
    for view, attempt in zip(views, attempts):
        number, phrase, status = parse_answer(attempt.get("answer", ""),
                                               [view], max_chars)
        attempt["status"] = status
        if number is None:
            proposals.append(None)
            continue
        issues = boundary_checks(view, phrase)
        attempt["boundary_issues"] = issues
        if issues:
            proposals.append(None)
            continue
        proposal = proposed_prediction(row, [view], number, phrase, max_chars)
        proposals.append(proposal if proposal["scores"]["changed"] else None)
    return proposals


def choose_outputs(row, item, proposals, ranked_choice, max_chars):
    valid = [index for index, proposal in enumerate(proposals) if proposal is not None]
    empty = make_prediction(row, None, None, None, "", max_chars)
    first = proposals[valid[0]] if valid else empty
    chosen = proposals[ranked_choice] if ranked_choice in valid else empty
    return {"v2_forced": item["v2_forced"], "first_valid": first,
            "reranked": chosen,
            "reranked_or_v2": chosen if chosen["scores"]["changed"]
            else item["v2_forced"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--v2-predictions", type=Path, required=True)
    parser.add_argument("--reuse-v13", type=Path, required=True,
                        help="Existing base or matching-adapter V13 predictions.jsonl")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=20)
    parser.add_argument("--max-candidates", type=int, default=2)
    parser.add_argument("--max-input-tokens", type=int, default=768)
    parser.add_argument("--max-judge-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--max-span-chars", type=int, default=160)
    args = parser.parse_args()
    if min(args.max_rows, args.max_candidates, args.max_input_tokens,
           args.max_judge_tokens,
           args.max_new_tokens, args.max_span_chars) < 1:
        parser.error("all limits must be positive")
    prior = [json.loads(line) for line in args.v2_predictions.open(encoding="utf-8")
             if line.strip()][:args.max_rows]
    reused = [json.loads(line) for line in args.reuse_v13.open(encoding="utf-8")
              if line.strip()][:args.max_rows]
    rows = {row["id"]: row for row in load(args.data, "dev")}
    if not prior or len(reused) < len(prior):
        parser.error("missing paired V2 or V13 rows")
    reuse_protocol = json.loads((args.reuse_v13.parent / "protocol.json").read_text(
        encoding="utf-8"))
    adapter_hash = sha256(args.adapter / "adapter_model.safetensors") if args.adapter else None
    if (reuse_protocol.get("model") != MODEL or
            reuse_protocol.get("data_sha256") != sha256(args.data) or
            reuse_protocol.get("v2_predictions_sha256") != sha256(args.v2_predictions) or
            reuse_protocol.get("adapter_weights_sha256") != adapter_hash or
            reuse_protocol.get("max_input_tokens") != args.max_input_tokens or
            reuse_protocol.get("max_new_tokens") != args.max_new_tokens or
            reuse_protocol.get("max_span_chars") != args.max_span_chars or
            reuse_protocol.get("max_candidates", 0) < args.max_candidates):
        parser.error("reused V13 predictions use a different model or protocol")
    if args.adapter and not (args.adapter / "adapter_config.json").is_file():
        parser.error("adapter missing")
    for item, old in zip(prior, reused):
        row = rows.get(item["id"])
        if (row is None or old["id"] != item["id"] or
                old["source"] != row["source"] or item["source"] != row["source"] or
                item["gold_full"] != row["gold"] or old["gold_full"] != row["gold"]):
            parser.error("reused rows or development source do not match")
    protocol = {"role": "seen_multicandidate_qwen14_v14_diagnostic",
                "ids": [item["id"] for item in prior], "model": MODEL,
                "data_sha256": sha256(args.data),
                "v2_predictions_sha256": sha256(args.v2_predictions),
                "reuse_v13_sha256": sha256(args.reuse_v13),
                "adapter_weights_sha256": adapter_hash,
                "code_sha256": sha256(Path(__file__)),
                "max_candidates": args.max_candidates,
                "max_input_tokens": args.max_input_tokens,
                "max_judge_tokens": args.max_judge_tokens,
                "max_new_tokens": args.max_new_tokens,
                "max_span_chars": args.max_span_chars,
                "do_sample": False, "enable_thinking": False}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    if (protocol_path.exists() and
            json.loads(protocol_path.read_text(encoding="utf-8")) != protocol):
        parser.error("output directory contains another protocol")
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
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
    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    results = []
    for position, (item, old) in enumerate(zip(prior, reused), 1):
        row = rows[item["id"]]
        cached = completed / f"{position:04d}.json"
        if cached.exists():
            result = json.loads(cached.read_text(encoding="utf-8"))
            if result["id"] != item["id"] or result["source"] != row["source"]:
                raise ValueError("cached row mismatch")
        else:
            views = candidate_view(inference_view(row), item, args.max_candidates)
            if views != old["candidate_views"][:len(views)]:
                raise ValueError("reused V13 candidate views differ")
            attempts = []
            for index, view in enumerate(views):
                if index < len(old["attempts"]):
                    attempts.append({"answer": old["attempts"][index]["answer"],
                                     "reused": True})
                else:
                    raw, status, length = generate(
                        model, tokenizer, focused_messages(inference_view(row), view),
                        args.max_input_tokens, args.max_new_tokens)
                    attempts.append({"answer": raw, "generation_status": status,
                                     "input_tokens": length, "reused": False})
            proposals = proposals_from_attempts(row, views, attempts,
                                                 args.max_span_chars)
            valid = [i for i, proposal in enumerate(proposals) if proposal is not None]
            if len(valid) < 2:
                choice = valid[0] if valid else None
                judge_raw, judge_status = "", "single_or_no_valid_proposal"
            else:
                judge_raw, generation_status, length = generate(
                    model, tokenizer, judge_messages(inference_view(row), views, proposals),
                    args.max_judge_tokens, 32)
                choice, judge_status = parse_choice(judge_raw, valid)
                if generation_status == "input_too_long":
                    judge_status = generation_status
                if judge_status not in ("valid", "abstained"):
                    choice = valid[0]
            outputs = choose_outputs(row, item, proposals, choice,
                                     args.max_span_chars)
            result = {"id": item["id"], "source": row["source"],
                      "gold_full": row["gold"], "candidate_views": views,
                      "attempts": attempts, "proposals": proposals,
                      "first_valid_candidate": valid[0] if valid else None,
                      "ranked_candidate": choice, "judge_answer": judge_raw,
                      "judge_status": judge_status,
                      "gold_splice_reachable": [exact_splice_reachable(row, view)
                                                 for view in views], **outputs}
            temporary = cached.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temporary.replace(cached)
        results.append(result)
        print(f"V14 {position}/{len(prior)} first={result['first_valid_candidate']} "
              f"ranked={result['ranked_candidate']} "
              f"exact={result['reranked_or_v2']['scores']['full_exact']}", flush=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    summary = {"role": protocol["role"], "n": len(results),
               "conditions": {name: summarize(results, name) for name in
                              ("v2_forced", "first_valid", "reranked", "reranked_or_v2")},
               "choice_changes": sum(result["ranked_candidate"] !=
                                     result["first_valid_candidate"] for result in results),
               "selected_second": sum(result["ranked_candidate"] == 1
                                      for result in results),
               "judge_statuses": dict(Counter(result["judge_status"]
                                              for result in results)),
               "gold_splice_reachable": {str(k): sum(any(flags[:k]) for flags in
                                                   (r["gold_splice_reachable"] for r in results))
                                         for k in range(1, args.max_candidates + 1)},
               "warning": "Gold reachability is a post-inference diagnostic. "
                          "Inspected silver data; factual support requires review."}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output / "manual_review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "id", "source", "gold", "v2", "first_valid", "reranked", "reranked_or_v2",
            "candidate_views", "proposals", "judge_answer", "semantic_complete",
            "evidence_support", "notes"])
        writer.writeheader()
        for result in results:
            writer.writerow({"id": result["id"], "source": result["source"],
                             "gold": result["gold_full"],
                             "v2": result["v2_forced"]["full"],
                             "first_valid": result["first_valid"]["full"],
                             "reranked": result["reranked"]["full"],
                             "reranked_or_v2": result["reranked_or_v2"]["full"],
                             "candidate_views": json.dumps(result["candidate_views"],
                                                           ensure_ascii=False),
                             "proposals": json.dumps(result["proposals"],
                                                     ensure_ascii=False),
                             "judge_answer": result["judge_answer"]})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
