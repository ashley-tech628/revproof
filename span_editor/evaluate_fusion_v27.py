"""Reuse frozen Qwen outputs; generate T5Gemma/copy edits; rerank revisions."""

import argparse
from collections import Counter
import json
from pathlib import Path

from span_editor.common import sha256
from span_editor.evaluate import edit_content_f1
from span_editor.fusion_v27 import (candidate, copy_phrases, parse_t5,
                                    rank_text, selected_location, t5_prompt)
from span_editor.validate_locator_v25 import select_frozen_rows


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def qwen_candidate(row, saved):
    loc = selected_location(saved)
    phrase = saved.get("predicted", {}).get("phrase")
    return candidate(row, loc, phrase, "qwen") if loc else None


def t5_phrases(model, tokenizer, row, loc, torch):
    prompt = t5_prompt(row, loc)
    templated = bool(getattr(tokenizer, "chat_template", None))
    if templated:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True)
    batch = tokenizer(prompt, return_tensors="pt", truncation=True,
                      max_length=768,
                      add_special_tokens=not templated).to(model.device)
    with torch.inference_mode():
        outputs = model.generate(**batch, max_new_tokens=80, num_beams=2,
                                 num_return_sequences=2, do_sample=False)
    old = row["source_sentences"][loc["sentence_index"]]
    phrases = []
    for ids in outputs:
        raw = tokenizer.decode(ids, skip_special_tokens=True)
        phrase = parse_t5(raw, old, loc["start"], loc["end"])
        if phrase and phrase not in phrases:
            phrases.append(phrase)
    return phrases


def row_candidates(row, qwen, model, tokenizer, torch):
    loc = selected_location(qwen)
    if not loc:
        return [], {"t5": "no_selected_location"}
    pool = []
    original = qwen_candidate(row, qwen)
    if original:
        pool.append(original)
    statuses = {}
    if model is not None:
        try:
            phrases = t5_phrases(model, tokenizer, row, loc, torch)
            statuses["t5"] = "valid" if phrases else "empty_or_invalid"
            pool.extend(x for phrase in phrases
                        if (x := candidate(row, loc, phrase, "t5gemma")))
        except RuntimeError as error:
            if "out of memory" not in str(error).lower():
                raise
            statuses["t5"] = "out_of_memory"
            torch.cuda.empty_cache()
    pool.extend(x for phrase in copy_phrases(row, loc, limit=2)
                if (x := candidate(row, loc, phrase, "evidence_copy")))
    unique = {}
    for c in pool:
        key = c["full"]
        if key in unique:
            unique[key]["branches"].append(c["branch"])
        else:
            unique[key] = {**c, "branches": [c["branch"]]}
    return list(unique.values()), statuses


def choose(row, candidates, model, tokenizer, max_tokens, torch):
    if not candidates:
        return None
    batch = tokenizer([rank_text(row, c) for c in candidates],
                      padding=True, truncation=True, max_length=max_tokens,
                      return_tensors="pt").to(model.device)
    with torch.inference_mode():
        scores = model(**batch).logits[:, 1].float().tolist()
    for c, score in zip(candidates, scores):
        c["rank_score"] = score
    return max(range(len(candidates)), key=lambda i: (scores[i], -i))


def summarize(saved, target):
    base = sum(x["qwen_full"] == x["gold"] for x in saved)
    selected = sum(x["selected_full"] == x["gold"] for x in saved)
    union = sum(any(c["full"] == x["gold"] for c in x["candidates"])
                for x in saved)
    branches = ("qwen", "t5gemma", "evidence_copy")
    return {"role": "v27_frozen_development_fusion_pilot", "n": len(saved),
            "target_n": target, "qwen_exact": base, "candidate_union_exact": union,
            "selected_exact": selected,
            "paired_gains": sum(x["selected_full"] == x["gold"] and
                                x["qwen_full"] != x["gold"] for x in saved),
            "paired_losses": sum(x["selected_full"] != x["gold"] and
                                 x["qwen_full"] == x["gold"] for x in saved),
            "branch_exact": {b: sum(any(b in c["branches"] and
                                          c["full"] == x["gold"]
                                          for c in x["candidates"]) for x in saved)
                             for b in branches},
            "branch_extra_beyond_qwen": {b: sum(x["qwen_full"] != x["gold"] and
                                                any(b in c["branches"] and
                                                    c["full"] == x["gold"]
                                                    for c in x["candidates"])
                                            for x in saved) for b in branches[1:]},
            "selected_branches": dict(Counter(x["selected_branch"] for x in saved)),
            "candidate_counts": dict(Counter(len(x["candidates"]) for x in saved)),
            "mean_edit_content_f1": {
                "qwen": sum(edit_content_f1(x["source"], x["qwen_full"], x["gold"])
                            for x in saved) / len(saved),
                "selected": sum(edit_content_f1(x["source"], x["selected_full"], x["gold"])
                                for x in saved) / len(saved)},
            "warning": "Frozen development silver labels. T5Gemma is zero-shot in this pilot; synthetic-negative ranker is train-only. Candidate union is an oracle diagnostic, not achieved accuracy or factual support."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "inspected_predictions", "qwen_predictions",
                 "ranker", "output"):
        ap.add_argument("--" + name.replace("_", "-"), required=True, type=Path)
    ap.add_argument("--t5-model", default="google/t5gemma-l-l-ul2-it")
    ap.add_argument("--skip-t5", action="store_true")
    ap.add_argument("--max-rows", type=int, default=100)
    ap.add_argument("--stop-after", type=int, default=30)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.stop_after <= args.max_rows <= 300:
        ap.error("require 1 <= stop-after <= max-rows <= 300")
    frozen = select_frozen_rows(args.data, args.split, args.inspected_predictions)
    all_qwen = read_jsonl(args.qwen_predictions)
    if (len(all_qwen) != 300 or
            [x["id"] for x in all_qwen] != [r["id"] for r in frozen] or
            any(x["source"] != r["source"] for x, r in zip(all_qwen, frozen))):
        ap.error("Qwen file is not the paired frozen 300-row baseline")
    ranker_protocol_file = args.ranker / "protocol.json"
    if not (args.ranker / "model" / "config.json").is_file() or not ranker_protocol_file.is_file():
        ap.error("trained V27 ranker model/protocol missing")
    rp = json.loads(ranker_protocol_file.read_text(encoding="utf-8"))
    if rp.get("role") != "v27_train_only_listwise_revision_ranker":
        ap.error("wrong ranker role")
    rows, prior = frozen[:args.max_rows], all_qwen[:args.max_rows]
    protocol = {"role": "v27_frozen_development_fusion_pilot",
                "ids": [r["id"] for r in rows], "data_sha256": sha256(args.data),
                "split_sha256": sha256(args.split),
                "qwen_predictions_sha256": sha256(args.qwen_predictions),
                "ranker_protocol_sha256": sha256(ranker_protocol_file),
                "t5_model": None if args.skip_t5 else args.t5_model,
                "generation_budget": {"qwen": 1, "t5gemma_beams": 0 if args.skip_t5 else 2,
                                      "evidence_copy": 2},
                "candidate_location": "Qwen predicted location; no gold offsets/references"}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / "protocol.json"
    if protocol_file.is_file() and json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        ap.error("output directory uses a different protocol")
    protocol_file.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    if args.prepare_only:
        print(f"V27 inputs verified: {len(rows)} frozen articles", flush=True)
        return
    import torch
    from transformers import (AutoModelForSequenceClassification,
                              AutoModelForSeq2SeqLM, AutoTokenizer)
    if not torch.cuda.is_available():
        ap.error("CUDA GPU required")
    rank_tokenizer = AutoTokenizer.from_pretrained(args.ranker / "model", use_fast=True)
    ranker = AutoModelForSequenceClassification.from_pretrained(
        args.ranker / "model").to("cuda").eval()
    t5, t5_tokenizer = None, None
    completed = args.output / "completed_rows"
    completed.mkdir(exist_ok=True)
    pending = [i for i in range(args.stop_after)
               if not (completed / f"{i:04d}.json").is_file()]
    if pending and not args.skip_t5:
        t5_tokenizer = AutoTokenizer.from_pretrained(args.t5_model)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        try:
            t5 = AutoModelForSeq2SeqLM.from_pretrained(
                args.t5_model, torch_dtype=dtype, device_map="auto").eval()
        except Exception as error:
            raise RuntimeError(f"Cannot load {args.t5_model}. If access is gated, accept its model license and run `hf auth login`; otherwise retry with --skip-t5. Original: {error}") from error
    for i in pending:
        row, qwen = rows[i], prior[i]
        candidates, statuses = row_candidates(row, qwen, t5, t5_tokenizer, torch)
        chosen = choose(row, candidates, ranker, rank_tokenizer,
                        rp["max_tokens"], torch)
        original_full = qwen["predicted"]["full"]
        selected_full = candidates[chosen]["full"] if chosen is not None else original_full
        result = {"id": row["id"], "source": row["source"], "gold": row["gold"],
                  "qwen_full": original_full, "selected_full": selected_full,
                  "selected_branch": candidates[chosen]["branch"] if chosen is not None else "qwen_fallback",
                  "selected_index": chosen, "candidates": candidates,
                  "statuses": statuses}
        temporary = completed / f"{i:04d}.json.tmp"
        temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        temporary.replace(completed / f"{i:04d}.json")
        print(f"V27 FUSION {i+1}/{args.stop_after} candidates={len(candidates)} "
              f"branch={result['selected_branch']} exact={selected_full == row['gold']}", flush=True)
    saved = [json.loads((completed / f"{i:04d}.json").read_text(encoding="utf-8"))
             for i in range(args.stop_after)]
    if [x["id"] for x in saved] != [r["id"] for r in rows[:args.stop_after]]:
        ap.error("resume row IDs disagree with frozen split")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for x in saved:
            stream.write(json.dumps(x, ensure_ascii=False) + "\n")
    summary = summarize(saved, args.max_rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
