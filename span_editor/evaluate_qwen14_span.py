"""Evaluate Qwen3-14B as a V2 candidate selector and short-span reviser."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import unicodedata

from span_editor.common import sha256
from span_editor.evaluate import make_prediction, summarize
from span_editor.evaluate_v2 import inference_view
from span_editor.v2_data import load


MODEL = "Qwen/Qwen3-14B"


def candidate_view(source, prior, limit):
    views = []
    for original in prior["candidates"][:limit]:
        index = original["sentence_index"]
        if not 0 <= index < len(source["source_sentences"]):
            raise ValueError("candidate sentence index outside source")
        sentence = source["source_sentences"][index]
        start, end = original["start"], original["end"]
        if not 0 <= start < end <= len(sentence):
            raise ValueError("candidate span outside sentence")
        evidence_ids = original.get("infiller_evidence_ids") or [original["evidence_id"]]
        evidence_ids = list(dict.fromkeys(evidence_ids))[:3]
        if any(type(i) is not int or not 0 <= i < len(source["evidence_items"])
               for i in evidence_ids):
            raise ValueError("candidate evidence index outside input")
        views.append({"sentence_index": index, "start": start, "end": end,
                      "old_span": sentence[start:end],
                      "left": sentence[:start], "right": sentence[end:],
                      "marked_sentence": sentence[:start] + "<edit>" + sentence[start:end]
                      + "</edit>" + sentence[end:],
                      "evidence_ids": evidence_ids,
                      "evidence": [source["evidence_items"][i] for i in evidence_ids],
                      "v2_phrase": original.get("phrase", "")})
    return views


def format_evidence(item):
    """Expose a single table row as field/value pairs when its cells align."""
    if "[HEADER]" not in item or "[ROW]" not in item:
        return item
    prefix, table = item.split("[HEADER]", 1)
    header, row = table.split("[ROW]", 1)
    headings = [cell.strip() for cell in re.split(r"\[COL\]", header)[1:]]
    values = [cell.strip() for cell in re.split(r"\[COL\]", row)[1:]]
    if not headings or len(headings) != len(values):
        return item
    fields = "\n".join(f"    {heading or 'unlabeled column'} = {value}"
                       for heading, value in zip(headings, values))
    return f"{prefix.strip()}\n{fields}"


def build_messages(source, views, prompt_format="legacy"):
    if prompt_format not in ("legacy", "structured", "boundary"):
        raise ValueError("unknown prompt format")
    examples = []
    for number, view in enumerate(views):
        evidence = "\n".join(f"  [{i}] " +
                             (format_evidence(source["evidence_items"][i])
                              if prompt_format in ("structured", "boundary")
                              else source["evidence_items"][i])
                             for i in view["evidence_ids"])
        suggestion = (f"V2 suggestion: {view['v2_phrase']}\n"
                      if prompt_format == "legacy" else "")
        if prompt_format == "boundary":
            examples.append(f"Candidate {number}\n"
                            f"Left text, preserved: {view['left']}\n"
                            f"Old text to replace: {view['old_span']}\n"
                            f"Right text, preserved: {view['right']}\n"
                            f"Evidence:\n{evidence}")
        else:
            examples.append(f"Candidate {number}\nOld sentence: {view['marked_sentence']}\n"
                            f"{suggestion}Evidence:\n{evidence}")
    suggestion_instruction = ("The V2 suggestion is fallible. "
                              if prompt_format == "legacy" else "")
    system = (
        "You edit an old article using only the supplied evidence. Select one candidate "
        "whose old text is outdated. Replace only that candidate's old text. Keep all "
        "text outside the replacement exactly. A table row links values through its column headers; "
        "use the value in the relevant column, not a nearby date or another person's value. "
        + suggestion_instruction + "Output one JSON object with candidate (zero-based "
        "integer or null) and replacement (string). Use null and an empty replacement if "
        "none of the evidence supports a specific correction. Do not write a whole sentence."
    )
    if prompt_format == "boundary":
        system += (" The editor will concatenate left text, your replacement, and right text "
                   "without changing any of them. Include any grammar words needed inside your "
                   "replacement, and never repeat text already in the left or right text.")
    user = "Choose the supported factual update from these candidates.\n\n" + "\n\n".join(examples)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def boundary_checks(view, replacement):
    """Reject deterministic splice errors; leave factual support to human review."""
    def normalize(value):
        value = unicodedata.normalize("NFKC", value).casefold()
        return value.translate(str.maketrans("‐‑‒–—−", "------"))

    right = normalize(view["right"])
    phrase = normalize(replacement)
    overlap = max((length for length in range(4, min(len(right), len(phrase)) + 1)
                   if phrase.endswith(right[:length])), default=0)
    issues = []
    if overlap:
        issues.append("repeated_right_boundary")
    old = view["old_span"].lower()
    left = view["left"].lower()
    if (left.rstrip().endswith(("team", "club")) and
            old.startswith(("of the ", "in the ")) and
            not replacement.lower().startswith(("of ", "in "))):
        issues.append("missing_connector")
    return issues


def parse_answer(answer, views, max_chars):
    try:
        parsed = json.loads(answer.strip())
    except (TypeError, json.JSONDecodeError):
        return None, "", "invalid_json"
    if not isinstance(parsed, dict):
        return None, "", "invalid_format"
    number, replacement = parsed.get("candidate"), parsed.get("replacement")
    if number is None and replacement == "":
        return None, "", "abstained"
    if type(number) is not int or not 0 <= number < len(views):
        return None, "", "invalid_candidate"
    if not isinstance(replacement, str):
        return None, "", "invalid_replacement"
    if not replacement.strip() or "\n" in replacement or len(replacement) > max_chars:
        return None, "", "invalid_replacement"
    if replacement == views[number]["old_span"]:
        return None, "", "unchanged"
    return number, replacement, "valid"


def proposed_prediction(row, views, number, replacement, max_chars):
    if number is None:
        return make_prediction(row, None, None, None, "", max_chars)
    selected = views[number]
    return make_prediction(row, selected["sentence_index"], selected["start"],
                           selected["end"], replacement, max_chars)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--v2-predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-rows", type=int, default=20)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-span-chars", type=int, default=120)
    parser.add_argument("--prompt-format", choices=("legacy", "structured", "boundary"),
                        default="legacy")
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
        if row is None or item["source"] != row["source"] or item["gold_full"] != row["gold"]:
            parser.error("V2 predictions do not match development data")

    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {"role": "seen_qwen14_v2_candidate_diagnostic", "model": MODEL,
                "ids": [item["id"] for item in prior],
                "data_sha256": sha256(args.data),
                "v2_predictions_sha256": sha256(args.v2_predictions),
                "code_sha256": sha256(Path(__file__)),
                "max_candidates": args.max_candidates,
                "max_input_tokens": args.max_input_tokens,
                "max_new_tokens": args.max_new_tokens,
                "max_span_chars": args.max_span_chars,
                "prompt_format": args.prompt_format,
                "quantization": "bitsandbytes nf4", "do_sample": False,
                "enable_thinking": False}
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
    for position, item in enumerate(prior):
        row = rows[item["id"]]
        cached = completed / f"{position:04d}.json"
        if cached.exists():
            result = json.loads(cached.read_text(encoding="utf-8"))
            if result["id"] != item["id"]:
                raise ValueError("cached ID mismatch")
        else:
            source = inference_view(row)
            views = candidate_view(source, item, args.max_candidates)
            if not views:
                answer, status, number, replacement, token_count = "", "no_candidates", None, "", 0
            else:
                messages = build_messages(source, views, args.prompt_format)
                rendered = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                tokens = tokenizer(rendered, return_tensors="pt")
                token_count = tokens["input_ids"].shape[-1]
                if token_count > args.max_input_tokens:
                    answer, status, number, replacement = "", "input_too_long", None, ""
                else:
                    tokens = {key: value.to(model.device) for key, value in tokens.items()}
                    with torch.inference_mode():
                        generated = model.generate(
                            **tokens, do_sample=False, max_new_tokens=args.max_new_tokens,
                            pad_token_id=tokenizer.eos_token_id)
                    answer = tokenizer.decode(generated[0][token_count:], skip_special_tokens=True)
                    number, replacement, status = parse_answer(answer, views, args.max_span_chars)
            proposed = proposed_prediction(row, views, number, replacement, args.max_span_chars)
            selected = proposed if proposed["scores"]["changed"] else item["v2_forced"]
            issues = (boundary_checks(views[number], replacement)
                      if args.prompt_format == "boundary" and number is not None else [])
            checked = item["v2_forced"] if issues else selected
            result = {"id": item["id"], "source": row["source"], "gold_full": row["gold"],
                      "candidate_views": views, "input_tokens": token_count,
                      "raw_answer": answer, "status": status, "selected_candidate": number,
                      "boundary_issues": issues,
                      "v2_forced": item["v2_forced"], "qwen_raw": proposed,
                      "qwen_or_v2_fallback": selected,
                      "qwen_checked": checked}
            temporary = cached.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temporary.replace(cached)
        results.append(result)
        print(f"QWEN14 {position + 1}/{len(prior)} status={result['status']} "
              f"qwen_exact={result['qwen_raw']['scores']['full_exact']}", flush=True)

    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    summary = {"role": protocol["role"], "n": len(results),
               "statuses": dict(Counter(result["status"] for result in results)),
               "conditions": {name: summarize(results, name) for name in
                              ("v2_forced", "qwen_raw", "qwen_or_v2_fallback",
                               "qwen_checked")},
               "boundary_issues": dict(Counter(issue for result in results
                                                for issue in result["boundary_issues"])),
               "v2_proposal_exact_upper_bound": sum(
                   any(make_prediction(rows[result["id"]], view["sentence_index"],
                                       view["start"], view["end"], view["v2_phrase"],
                                       args.max_span_chars)["scores"]["full_exact"]
                       for view in result["candidate_views"]
                       if view["v2_phrase"] and len(view["v2_phrase"]) <= args.max_span_chars)
                   for result in results),
               "warning": "Seen silver data; semantic success and support require manual review."}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output / "manual_review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "source", "evidence", "gold",
                              "v2", "qwen", "fallback", "checked", "raw_answer", "status",
                              "boundary_issues",
                              "semantic_complete", "evidence_support", "notes"])
        writer.writeheader()
        for result in results:
            views = result["candidate_views"]
            number = result["selected_candidate"]
            evidence = "\n".join(views[number]["evidence"]) if number is not None else ""
            writer.writerow({"id": result["id"], "source": result["source"],
                             "evidence": evidence, "gold": result["gold_full"],
                             "v2": result["v2_forced"]["full"],
                             "qwen": result["qwen_raw"]["full"],
                             "fallback": result["qwen_or_v2_fallback"]["full"],
                             "checked": result["qwen_checked"]["full"],
                             "raw_answer": result["raw_answer"], "status": result["status"],
                             "boundary_issues": ",".join(result["boundary_issues"])})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
