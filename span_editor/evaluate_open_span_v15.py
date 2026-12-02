"""Colab-ready Qwen14 editor that may revise a span outside V2 proposals."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from span_editor.common import sha256
from span_editor.evaluate import make_prediction, summarize
from span_editor.evaluate_qwen14_span import MODEL, candidate_view, format_evidence
from span_editor.evaluate_v2 import inference_view
from span_editor.v2_data import load


NUMBER = re.compile(r"(?<!\w)\d[\d,./–-]*")


def prompt(source, prior, max_candidates, max_evidence):
    """Whitelisted input fields only; no reference IDs, gold or replacement."""
    views = candidate_view(source, prior, max_candidates)
    evidence_ids = []
    for view in views:
        for index in view["evidence_ids"]:
            if index not in evidence_ids and len(evidence_ids) < max_evidence:
                evidence_ids.append(index)
    if not evidence_ids:
        for pair in prior.get("ranked_pairs", []):
            index = pair["evidence_id"]
            if index not in evidence_ids and 0 <= index < len(source["evidence_items"]):
                evidence_ids.append(index)
            if len(evidence_ids) >= max_evidence:
                break
    sentences = "\n".join(f"[{i}] {sentence}"
                          for i, sentence in enumerate(source["source_sentences"]))
    hints = "\n".join(
        f"{i}: sentence {view['sentence_index']}; possible old text: "
        f"{view['old_span']}" for i, view in enumerate(views))
    evidence = "\n".join(
        f"[{i}] {format_evidence(source['evidence_items'][i])}"
        for i in evidence_ids)
    system = (
        "You update one outdated fact in an old article from newly supplied evidence. "
        "Choose the exact old substring to replace yourself; the locator hints may "
        "be too narrow, too wide, or in the wrong sentence. Keep every other "
        "character in the article unchanged. A table row connects values by its "
        "column headings. Keep role, club, league, date and loan qualifiers "
        "attached to the correct entity. If no supported correction is available, "
        "return null and empty strings. Respond with one JSON object only: "
        "{\"sentence_index\": integer_or_null, \"old_span\": string, "
        "\"new_span\": string, \"evidence_ids\": [integer]}. "
        "The old_span must occur verbatim exactly once in the chosen old sentence. "
        "Do not output an entire revised article or sentence."
    )
    user = ("Old article sentences:\n" + sentences + "\n\nLocator hints:\n"
            + hints + "\n\nNew evidence:\n" + evidence)
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}], evidence_ids


def parse_patch(raw, source, shown_ids, max_span_chars):
    try:
        value = json.loads(raw.strip())
    except (TypeError, json.JSONDecodeError):
        try:
            value = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
        except (AttributeError, ValueError, json.JSONDecodeError):
            return None, "invalid_json"
    if not isinstance(value, dict):
        return None, "invalid_format"
    index = value.get("sentence_index")
    old, new, refs = (value.get("old_span"), value.get("new_span"),
                      value.get("evidence_ids"))
    if index is None and old == new == "":
        return None, "abstained"
    sentences = source["source_sentences"]
    if type(index) is not int or not 0 <= index < len(sentences):
        return None, "invalid_sentence"
    if (not isinstance(old, str) or not isinstance(new, str) or not old or not new
            or len(old) > max_span_chars or len(new) > max_span_chars
            or "\n" in old or "\n" in new or old == new):
        return None, "invalid_span_text"
    if sentences[index].count(old) != 1:
        return None, "old_span_not_unique"
    if (not isinstance(refs, list) or not 1 <= len(refs) <= 3 or
            any(type(ref) is not int or ref not in shown_ids for ref in refs)):
        return None, "invalid_evidence_ids"
    start = sentences[index].index(old)
    end = start + len(old)
    evidence = " ".join(source["evidence_items"][ref] for ref in refs)
    available_numbers = set(NUMBER.findall(evidence)) | set(NUMBER.findall(sentences[index]))
    if any(number not in available_numbers for number in NUMBER.findall(new)):
        return None, "new_number_absent_from_context"
    right = sentences[index][end:]
    return {"sentence_index": index, "start": start, "end": end,
            "old_span": old, "new_span": new, "evidence_ids": refs,
            "possible_right_overlap": bool(right[:4] and
                                           new.casefold().endswith(right[:4].casefold()))}, "valid"


def evaluate_one(row, item, tokenizer, model, args):
    import torch
    source = inference_view(row)
    messages, shown_ids = prompt(source, item, args.max_candidates,
                                 args.max_evidence)
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    tokens = tokenizer(rendered, return_tensors="pt", truncation=False)
    length = tokens["input_ids"].shape[-1]
    if length > args.max_input_tokens:
        raw, status, patch = "", "input_too_long", None
    else:
        tokens = {key: value.to(model.device) for key, value in tokens.items()}
        with torch.inference_mode():
            output = model.generate(**tokens, do_sample=False,
                                    max_new_tokens=args.max_new_tokens,
                                    pad_token_id=tokenizer.eos_token_id)
        raw = tokenizer.decode(output[0][length:], skip_special_tokens=True)
        patch, status = parse_patch(raw, source, shown_ids, args.max_span_chars)
    if patch:
        proposed = make_prediction(row, patch["sentence_index"], patch["start"],
                                   patch["end"], patch["new_span"],
                                   args.max_span_chars)
    else:
        proposed = make_prediction(row, None, None, None, "",
                                   args.max_span_chars)
    fallback = proposed if proposed["scores"]["changed"] else item["v2_forced"]
    return {"id": item["id"], "source": row["source"], "gold_full": row["gold"],
            "input_tokens": length, "shown_evidence_ids": shown_ids,
            "raw_answer": raw, "status": status, "patch": patch,
            "v2_forced": item["v2_forced"], "open_span": proposed,
            "open_or_v2": fallback}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--v2-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=20)
    parser.add_argument("--max-candidates", type=int, default=4)
    parser.add_argument("--max-evidence", type=int, default=5)
    parser.add_argument("--max-input-tokens", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--max-span-chars", type=int, default=160)
    args = parser.parse_args()
    if min(args.max_rows, args.max_candidates, args.max_evidence,
           args.max_input_tokens, args.max_new_tokens, args.max_span_chars) < 1:
        parser.error("all limits must be positive")
    prior = [json.loads(line) for line in args.v2_predictions.open(encoding="utf-8")
             if line.strip()][:args.max_rows]
    rows = {row["id"]: row for row in load(args.data, "dev")}
    if not prior or len({item["id"] for item in prior}) != len(prior):
        parser.error("empty or duplicate V2 predictions")
    for item in prior:
        row = rows.get(item["id"])
        if (row is None or item["source"] != row["source"] or
                item["gold_full"] != row["gold"]):
            parser.error("V2 predictions do not match development rows")
    protocol = {"role": "seen_open_span_qwen14_v15_diagnostic",
                "model": MODEL, "ids": [item["id"] for item in prior],
                "data_sha256": sha256(args.data),
                "v2_predictions_sha256": sha256(args.v2_predictions),
                "code_sha256": sha256(Path(__file__)),
                "max_candidates": args.max_candidates,
                "max_evidence": args.max_evidence,
                "max_input_tokens": args.max_input_tokens,
                "max_new_tokens": args.max_new_tokens,
                "max_span_chars": args.max_span_chars,
                "do_sample": False, "enable_thinking": False,
                "gold_used_in_prompt": False}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / "protocol.json"
    if (protocol_file.exists() and
            json.loads(protocol_file.read_text(encoding="utf-8")) != protocol):
        parser.error("output directory contains another protocol")
    protocol_file.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("Colab GPU required; select Runtime > Change runtime type > GPU")
    free, total = torch.cuda.mem_get_info()
    print(f"GPU {torch.cuda.get_device_name(0)}; free={free/2**30:.1f} GiB; "
          f"total={total/2**30:.1f} GiB", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported()
        else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, device_map="auto", quantization_config=quant).eval()
    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    results = []
    for position, item in enumerate(prior, 1):
        row = rows[item["id"]]
        cached = completed / f"{position:04d}.json"
        if cached.exists():
            result = json.loads(cached.read_text(encoding="utf-8"))
            if result["id"] != item["id"] or result["source"] != row["source"]:
                raise ValueError("cached prediction mismatch")
        else:
            result = evaluate_one(row, item, tokenizer, model, args)
            temporary = cached.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temporary.replace(cached)
        results.append(result)
        print(f"OPEN V15 {position}/{len(prior)} status={result['status']} "
              f"exact={result['open_or_v2']['scores']['full_exact']}", flush=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    summary = {"role": protocol["role"], "n": len(results),
               "conditions": {name: summarize(results, name) for name in
                              ("v2_forced", "open_span", "open_or_v2")},
               "statuses": dict(Counter(result["status"] for result in results)),
               "warning": "Inspected silver development rows; exact matching "
                          "does not establish factual support."}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2),
                                               encoding="utf-8")
    with (args.output / "manual_review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "id", "source", "shown_evidence", "gold", "v2", "open_span",
            "open_or_v2", "patch", "status", "semantic_complete",
            "evidence_support", "notes"])
        writer.writeheader()
        for result in results:
            row = rows[result["id"]]
            writer.writerow({"id": result["id"], "source": result["source"],
                             "shown_evidence": "\n".join(
                                 row["evidence_items"][i]
                                 for i in result["shown_evidence_ids"]),
                             "gold": result["gold_full"],
                             "v2": result["v2_forced"]["full"],
                             "open_span": result["open_span"]["full"],
                             "open_or_v2": result["open_or_v2"]["full"],
                             "patch": json.dumps(result["patch"], ensure_ascii=False),
                             "status": result["status"]})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
